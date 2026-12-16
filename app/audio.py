"""Live microphone analysis.

Fast thread : capture -> VAD -> pauses / loudness / rate  (every ~1 s)
Slow thread : pitch (pyin), SpeechBrain emotion, Whisper timing + language.
Audio stays in an in-memory ring buffer (last ~12 s) and is never written to disk.
"""
import queue
import threading
import time
from collections import deque

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from .config import CFG
from .models import EMO_NAMES

SR = 16000
BLOCK = 512                       # Silero VAD frame size at 16 kHz
BLOCK_S = BLOCK / SR
WIN_S = 8.0
MIN_PAUSE_S = 0.25


# ----------------------------------------------------------- pure helpers
def runs(flags: np.ndarray):
    """[(value, start, length), ...] for consecutive equal values."""
    if len(flags) == 0:
        return []
    idx = np.flatnonzero(np.diff(flags.astype(np.int8))) + 1
    starts = np.r_[0, idx]
    ends = np.r_[idx, len(flags)]
    return [(bool(flags[s]), int(s), int(e - s)) for s, e in zip(starts, ends)]


def pause_metrics(flags: np.ndarray):
    """Speech/pause statistics from per-block VAD flags (True = speech)."""
    if not flags.any():
        return None
    first, last = np.flatnonzero(flags)[[0, -1]]
    span_s = (last - first + 1) * BLOCK_S
    speech_s = float(flags.sum()) * BLOCK_S
    pauses = [ln * BLOCK_S for v, st, ln in runs(flags)
              if not v and st > first and st + ln <= last
              and ln * BLOCK_S >= MIN_PAUSE_S]
    return {"speech_s": speech_s,
            "speech_ratio": speech_s / span_s if span_s else 1.0,
            "pause_rate": len(pauses) * 60.0 / span_s if span_s >= 3 else 0.0,
            "mean_pause": float(np.mean(pauses)) if pauses else 0.0}


def syllable_rate(y: np.ndarray, flags: np.ndarray, speech_s: float):
    """Syllable-nuclei per speech second from energy-envelope peaks (language-agnostic proxy)."""
    if speech_s < 2 or len(y) < SR:
        return None
    hop = 160
    n = len(y) // hop
    env = np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    env = uniform_filter1d(env, 5)
    t_idx = (np.arange(n) * hop / SR / BLOCK_S).astype(int).clip(0, len(flags) - 1)
    sp = flags[t_idx]
    if sp.sum() < 50:
        return None
    prom = 0.12 * np.percentile(env[sp], 90)
    pk, _ = find_peaks(env, distance=8, prominence=prom)
    return float(sp[pk].sum()) / speech_s


def pitch_stats(y: np.ndarray):
    """f0 via probabilistic YIN. Returns median Hz, std (semitones), micro-variation."""
    import librosa
    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=400, sr=SR,
                                 frame_length=1024, hop_length=256)
    ok = voiced & np.isfinite(f0)
    if ok.sum() < 40:
        return None
    med = float(np.median(f0[ok]))
    st = np.clip(12 * np.log2(f0[ok] / med), -12, 12)
    both = ok[1:] & ok[:-1]
    micro = np.abs(12 * np.log2(f0[1:][both] / f0[:-1][both]))
    return {"pitch_median": med, "pitch_std": float(np.std(st)),
            "pitch_micro": float(np.median(micro)) if micro.size else 0.0}


# ------------------------------------------------------------ ring buffer
class AudioBuffer:
    def __init__(self, seconds=12):
        self.blocks = deque(maxlen=int(seconds / BLOCK_S))
        self.lock = threading.Lock()

    def add(self, blk, speech, db):
        with self.lock:
            self.blocks.append((blk, speech, db))

    def snapshot(self, seconds=WIN_S):
        with self.lock:
            items = list(self.blocks)[-int(seconds / BLOCK_S):]
        if not items:
            return np.zeros(0, np.float32), np.zeros(0, bool), np.zeros(0)
        y = np.concatenate([b for b, _, _ in items])
        return y, np.array([s for _, s, _ in items]), np.array([d for _, _, d in items])

    def speech_only(self, seconds=WIN_S):
        with self.lock:
            items = list(self.blocks)[-int(seconds / BLOCK_S):]
        sp = [b for b, s, _ in items if s]
        return np.concatenate(sp) if sp else np.zeros(0, np.float32)


# ------------------------------------------------------------------ worker
class AudioWorker:
    def __init__(self, engine, models, on_error):
        self.engine, self.m, self.on_error = engine, models, on_error
        self.q = queue.Queue()
        self.buf = AudioBuffer()
        self._stop = threading.Event()
        self.threads = []
        self.speech_s = 0.0
        self.lang = "unknown"          # unknown | en | other
        self.lang_code = ""
        self.energy_floor = -60.0

    # lifecycle ---------------------------------------------------------
    def start(self):
        self._stop.clear()
        for fn in (self._fast, self._slow):
            t = threading.Thread(target=fn, daemon=True)
            t.start()
            self.threads.append(t)

    def stop(self):
        self._stop.set()
        for t in self.threads:
            t.join(timeout=4)
        self.threads.clear()
        self.buf = AudioBuffer()       # drop all audio from memory

    # fast path ---------------------------------------------------------
    def _vad(self, blk, db):
        if self.m.vad is not None:
            import torch
            with torch.inference_mode():
                return float(self.m.vad(torch.from_numpy(blk), SR).item()) > 0.5
        # fallback: speech = clearly louder than a slowly adapting noise floor
        if db < self.energy_floor:
            self.energy_floor = db
        else:
            self.energy_floor += 0.01
        return db > max(self.energy_floor + 12, -50)

    def _fast(self):
        import sounddevice as sd
        last_data = time.monotonic()
        clip = deque(maxlen=int(WIN_S / BLOCK_S))
        recent = deque(maxlen=5)
        n = 0

        def cb(indata, frames, tinfo, status):
            self.q.put_nowait(indata[:, 0].copy())

        try:
            if self.m.vad is not None and hasattr(self.m.vad, "reset_states"):
                self.m.vad.reset_states()
            stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                                    blocksize=BLOCK, callback=cb)
            stream.start()
        except Exception as exc:
            self.engine.set_available(voice=False)
            self.on_error(f"Microphone unavailable: {exc}")
            return
        try:
            while not self._stop.is_set():
                try:
                    blk = self.q.get(timeout=0.25)
                except queue.Empty:
                    if time.monotonic() - last_data > 3:
                        self.engine.note("mic", "No audio from microphone")
                    continue
                last_data = time.monotonic()
                if len(blk) != BLOCK:
                    continue
                db = 20 * np.log10(float(np.sqrt(np.mean(blk ** 2))) + 1e-9)
                speech = self._vad(blk, db)
                recent.append(speech)
                self.engine.set_speaking(sum(recent) >= 3)
                clip.append(float(np.abs(blk).max()) > 0.99)
                self.buf.add(blk, speech, db)
                n += 1
                if n % 31 == 0:            # ~1 s of audio
                    self._tick(np.mean(clip) if clip else 0.0)
        finally:
            stream.stop()
            stream.close()

    def _tick(self, clip_frac):
        y, flags, db = self.buf.snapshot(WIN_S)
        if len(flags) < 3 / BLOCK_S:
            return
        now = time.monotonic()
        if not flags.any():
            self.speech_s = 0.0
            quiet = float(np.mean(db)) < -62
            self.engine.note("mic", "Microphone level is very low" if quiet else None)
            return
        pm = pause_metrics(flags)
        self.speech_s = pm["speech_s"]
        noise = float(np.percentile(db, 10))
        loud = float(np.median(db[flags]))
        quality_ok = (loud - noise) >= 8 and clip_frac < 0.02
        self.engine.note("mic", None if quality_ok else
                         ("Audio is clipping - lower mic gain" if clip_frac >= 0.02
                          else "Background noise is high - voice measurements paused"))
        d = dict(pm, quality_ok=quality_ok,
                 rms_db_mean=float(np.mean(db[flags])), rms_db_std=float(np.std(db[flags])))
        rate = syllable_rate(y, flags, pm["speech_s"])
        if rate is not None:
            d["syl_rate"] = rate
        self.engine.push_voice(now, d)

    # slow path ---------------------------------------------------------
    def _slow(self):
        nxt = {"pitch": 0.0, "whisper": 0.0, "emotion": 0.0}
        every = {"pitch": 2.0, "whisper": 8.0, "emotion": 4.0}
        while not self._stop.wait(0.3):
            now = time.monotonic()
            if self.speech_s < 3.0:
                continue
            for name in ("pitch", "whisper", "emotion"):
                if now < nxt[name]:
                    continue
                nxt[name] = now + every[name]
                try:
                    getattr(self, "_do_" + name)()
                except Exception as exc:          # a failing optional model must not stop the app
                    self.engine.note(name, f"{name} analysis error: {str(exc)[:60]}")
                    nxt[name] = now + 30

    def _do_pitch(self):
        y, flags, db = self.buf.snapshot(6.0)
        if len(y) < SR * 3:
            return
        st = pitch_stats(y)
        if st:
            self.engine.push_slow(time.monotonic(), st)

    def _do_whisper(self):
        if self.m.whisper is None:
            return
        y, flags, _ = self.buf.snapshot(10.0)
        if flags.sum() * BLOCK_S < 3.0:
            return
        segs, info = self.m.whisper.transcribe(
            y, beam_size=1, word_timestamps=True, vad_filter=False,
            condition_on_previous_text=False)
        words = [(w.start, w.end) for s in segs for w in (s.words or [])]  # text is discarded
        self.lang_code = info.language
        self.lang = "en" if (info.language == "en" and info.language_probability >= 0.5) \
            else "other"
        self.engine.set_meta(lang=self.lang, lang_code=self.lang_code)
        if len(words) >= 6:
            span = words[-1][1] - words[0][0]
            if span >= 3:
                gaps = [b[0] - a[1] for a, b in zip(words[:-1], words[1:])]
                self.engine.push_slow(time.monotonic(), {
                    "word_rate": len(words) / span,
                    "hesitations": sum(g > 0.35 for g in gaps) * 60.0 / span})

    def _do_emotion(self):
        m = self.m
        if m.emotion is None:
            self.engine.set_meta(emotion="off (model unavailable)")
            return
        allowed = self.lang == "en" or (CFG["assume_english"] and self.lang != "other")
        if not allowed:
            why = (f"non-English speech detected: {self.lang_code}" if self.lang == "other"
                   else "language not verified")
            self.engine.set_meta(emotion=f"off ({why}; model is English-only)")
            return
        y = self.buf.speech_only(8.0)
        if len(y) < SR * 2.5:
            return
        import torch
        with torch.inference_mode():
            wav = torch.from_numpy(y).unsqueeze(0).to(m.device)
            out_prob, score, idx, _ = m.emotion.classify_batch(wav)
            p = out_prob.squeeze(0).float().cpu()
            p = torch.exp(p) if bool((p <= 0).all()) else torch.softmax(p, dim=-1)
            p = (p / p.sum()).numpy()
        labels = m.emo_labels
        top = int(np.argmax(p))
        p_neu = float(p[labels.index("neu")]) if "neu" in labels else 0.0
        self.engine.push_slow(time.monotonic(), {"emo_nonneutral": 1.0 - p_neu})
        self.engine.set_meta(emotion=f"{EMO_NAMES.get(labels[top], labels[top])} "
                                     f"({p[top]:.0%}, English model)")
