"""Behavioral Signal Activity Index engine.

This module NEVER decides whether anyone is lying. It measures how far the
current behaviour (face, voice, body) has moved away from the same person's
own baseline recorded at the start of the session.

Method (all steps are deterministic and documented in README.md):
 1. Every ~0.5 s each channel turns its recent window (6 s) into a few
    measurable features (e.g. head speed in deg/s, pause rate per minute).
 2. During the first `calibration_seconds` the engine only learns each
    feature's median and spread (robust MAD) -> the personal baseline.
    No model is trained; this is a plain statistic of your own session.
 3. After calibration every feature gets a deviation z = |x - median| / sigma
    and a score s = clip((z - 0.5) / 3.5, 0, 1)   (z<=0.5 -> 0, z>=4 -> 1).
 4. A feature can contribute at most FEATURE_CAP (0.8), so one extreme signal
    cannot dominate its channel; a channel needs >= 2 features to count.
 5. Channel score = mean of its capped feature scores.
    Index = 100 * weighted mean of available channels
    (face 0.4, voice 0.4, body 0.2; missing channels are re-normalised away).
 6. The index is smoothed with an exponential moving average.
 If nothing reliable is available the state is "insufficient" - never a guess.
"""
import math
import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

WINDOW = 6.0            # seconds of data per feature window
MIN_BASE = 12           # baseline samples needed per feature
FEATURE_CAP = 0.8
INFLATE = 1.5           # windows overlap -> MAD under-states true spread
CHANNEL_WEIGHTS = {"face": 0.4, "voice": 0.4, "body": 0.2}
EMA_ALPHA = 0.3

# name: (channel, human label, minimum sigma used when baseline spread is tiny)
FEATURES = {
    "expr_motion":          ("face", "facial expression movement", 0.02),
    "expr_motion_speaking": ("face", "facial movement while speaking", 0.02),
    "mouth_motion":         ("face", "mouth movement", 0.04),
    "head_motion":          ("face", "head movement", 2.0),
    "gaze_shift":           ("face", "gaze shifts", 0.05),
    "blink_rate":           ("face", "blink rate", 4.0),
    "smile_level":          ("face", "smile level", 0.05),
    "upper_motion":         ("body", "upper-body movement", 0.05),
    "hand_motion":          ("body", "hand movement", 0.10),
    "posture_tilt":         ("body", "shoulder tilt", 2.0),
    "posture_lean":         ("body", "leaning toward/away from camera", 0.02),
    "pitch_median":         ("voice", "voice pitch", 8.0),
    "pitch_std":            ("voice", "pitch variation", 0.5),
    "pitch_micro":          ("voice", "pitch micro-variation", 0.2),
    "rms_db_mean":          ("voice", "loudness", 2.0),
    "rms_db_std":           ("voice", "loudness variation", 1.5),
    "pause_rate":           ("voice", "pausing frequency", 4.0),
    "mean_pause":           ("voice", "pause length", 0.15),
    "speech_ratio":         ("voice", "speech/silence balance", 0.08),
    "syl_rate":             ("voice", "speaking rate", 0.6),
    "word_rate":            ("voice", "word rate", 0.6),
    "hesitations":          ("voice", "hesitation gaps", 3.0),
    "emo_nonneutral":       ("voice", "vocal emotion intensity", 0.15),
}
VOICE_FAST = ("pause_rate", "mean_pause", "speech_ratio", "syl_rate",
              "rms_db_mean", "rms_db_std")
SLOW_MAX_AGE = {"pitch_median": 6, "pitch_std": 6, "pitch_micro": 6,
                "word_rate": 20, "hesitations": 20, "emo_nonneutral": 15}


@dataclass
class FaceSample:
    t: float
    expr: np.ndarray      # non-mouth, non-eye blendshapes
    mouth: np.ndarray     # mouth / jaw blendshapes
    head: np.ndarray      # yaw, pitch, roll in degrees
    gaze: np.ndarray      # eye-in-head (gx, gy) from eyeLook* blendshapes
    blink: float          # mean eyeBlink score 0..1
    smile: float
    speaking: bool = False


@dataclass
class BodySample:
    t: float
    mid: np.ndarray       # shoulder midpoint (pixels)
    width: float          # shoulder width (pixels)
    tilt: float           # shoulder line tilt (deg)
    nose: np.ndarray
    wrists: np.ndarray    # (2, 2) pixels, NaN when not visible


class Baseline:
    def __init__(self, min_sigma: float):
        self.min_sigma = min_sigma
        self.vals = deque(maxlen=80)
        self.last = -1.0
        self.ready = False
        self.med = 0.0
        self.sigma = 1.0

    def add(self, v: float, stamp: float, may_freeze: bool) -> None:
        if stamp <= self.last:
            return                      # same measurement as last tick
        self.last = stamp
        self.vals.append(float(v))
        if may_freeze and len(self.vals) >= MIN_BASE:
            a = np.asarray(self.vals)
            self.med = float(np.median(a))
            mad = float(np.median(np.abs(a - self.med)))
            self.sigma = max(1.4826 * mad * INFLATE, self.min_sigma)
            self.ready = True

    def score(self, v: float) -> float:
        z = abs(v - self.med) / self.sigma
        return float(min(1.0, max(0.0, (z - 0.5) / 3.5)))


def _wrap(d: np.ndarray) -> np.ndarray:
    return (d + 180.0) % 360.0 - 180.0


def interpret(state, index, contribs, reason, remaining):
    if state == "idle":
        return ("Press START ANALYSIS. Speak naturally for about 15 seconds "
                "so your own baseline can be measured.")
    if state == "calibrating":
        return (f"Measuring your personal baseline... {remaining}s. "
                "Speak naturally about anything neutral.")
    if state == "insufficient":
        return "Insufficient data for analysis. " + reason
    names = ", ".join(lbl for lbl, _ in contribs)
    chans = {ch for _, ch in contribs}
    adj = {"voice": "vocal", "face": "facial", "body": "body-movement"}
    if index < 25:
        return "Behavioral signal activity is low."
    if index < 50:
        return "Moderate activity compared with your baseline - inconclusive."
    word = "Noticeable" if index < 75 else "Elevated"
    if len(chans) == 1:
        text = f"{word} {adj[next(iter(chans))]} activity detected"
    elif contribs:
        text = f"{word} changes detected"
    else:
        return f"{word} changes detected across several signals."
    return f"{text}: {names}." if names else text + "."


class Engine:
    def __init__(self, calibration_seconds: float = 15.0):
        self.lock = threading.RLock()
        self.cal = float(calibration_seconds)
        self.running = False
        self._reset()

    # ------------------------------------------------------------ lifecycle
    def _reset(self):
        self.face = deque(maxlen=700)
        self.body = deque(maxlen=400)
        self.blinks = deque(maxlen=60)
        self._eyes_closed = False
        self._closed_since = 0.0
        self.speaking = False
        self.voice = None                 # (t, dict)
        self.slow = {}                    # name -> (t, value)
        self.base = {n: Baseline(v[2]) for n, v in FEATURES.items()}
        self.avail = {"face": True, "body": True, "voice": True}
        self.index = None
        self.state = "idle"
        self.reason = ""
        self.contribs = []
        self.chan_status = {"face": "-", "body": "-", "voice": "-"}
        self.chan_scores = {}
        self.meta = {"emotion": "", "lang": "unknown"}
        self.notes = {}
        self.t0 = 0.0

    def start(self, now, face=True, body=True, voice=True):
        with self.lock:
            self._reset()
            self.t0 = now
            self.avail = {"face": face, "body": body, "voice": voice}
            self.state = "calibrating"
            self.running = True

    def stop(self):
        with self.lock:
            self.running = False
            self._reset()

    def set_available(self, **kw):
        with self.lock:
            self.avail.update(kw)

    def note(self, key, text):
        with self.lock:
            if text:
                self.notes[key] = text
            else:
                self.notes.pop(key, None)

    def set_meta(self, **kw):
        with self.lock:
            self.meta.update(kw)

    # --------------------------------------------------------------- inputs
    def set_speaking(self, flag: bool):
        self.speaking = bool(flag)

    def push_face(self, s: FaceSample):
        with self.lock:
            if not self.running:
                return
            s.speaking = self.speaking
            self.face.append(s)
            closed = s.blink > (0.35 if self._eyes_closed else 0.55)
            if closed and not self._eyes_closed:
                self._closed_since = s.t
            elif not closed and self._eyes_closed:
                if s.t - self._closed_since <= 0.6:    # longer = eyes shut, not a blink
                    self.blinks.append(s.t)
            self._eyes_closed = closed

    def push_body(self, s: BodySample):
        with self.lock:
            if self.running:
                self.body.append(s)

    def push_voice(self, t, d: dict):
        with self.lock:
            if self.running:
                self.voice = (t, d)

    def push_slow(self, t, d: dict):
        with self.lock:
            if self.running:
                for k, v in d.items():
                    self.slow[k] = (t, float(v))

    # ------------------------------------------------------------- channels
    def _face_feats(self, now):
        if not self.avail["face"]:
            return None, "off"
        S = [s for s in self.face if now - s.t <= WINDOW]
        if not S or now - S[-1].t > 1.5:
            return None, "no face"
        ex, mo, hd, gz, ex_sp = [], [], [], [], []
        for a, b in zip(S[:-1], S[1:]):
            dt = b.t - a.t
            if dt <= 0 or dt > 0.25:
                continue                       # gap in tracking
            dt = max(dt, 1 / 60)
            e = float(np.abs(b.expr - a.expr).mean()) / dt
            ex.append(e)
            if b.speaking and a.speaking:
                ex_sp.append(e)
            mo.append(float(np.abs(b.mouth - a.mouth).mean()) / dt)
            hd.append(float(np.linalg.norm(_wrap(b.head - a.head))) / dt)
            gz.append(float(np.linalg.norm(b.gaze - a.gaze)) / dt)
        if len(ex) < 20:
            return None, "warming up"
        out = {"expr_motion": np.mean(ex), "mouth_motion": np.mean(mo),
               "head_motion": np.mean(hd), "gaze_shift": np.mean(gz),
               "smile_level": np.mean([s.smile for s in S])}
        if len(ex_sp) >= 45:                  # ~1.5 s of speaking frames
            out["expr_motion_speaking"] = np.mean(ex_sp)
        S10 = [s for s in self.face if now - s.t <= 10.0]
        if S10 and S10[-1].t - S10[0].t >= 8.0:
            span = S10[-1].t - S10[0].t
            n = sum(1 for t in self.blinks if now - t <= 10.0)
            out["blink_rate"] = n * 60.0 / span
        return {k: (float(v), now) for k, v in out.items()}, "tracking"

    def _body_feats(self, now):
        if not self.avail["body"]:
            return None, "off"
        S = [s for s in self.body if now - s.t <= WINDOW]
        if not S or now - S[-1].t > 1.5:
            return None, "not in frame"
        up, hand = [], []
        for a, b in zip(S[:-1], S[1:]):
            dt = b.t - a.t
            if dt <= 0 or dt > 0.6:
                continue
            w = max(b.width, 1.0)
            up.append((np.linalg.norm(b.mid - a.mid) + np.linalg.norm(b.nose - a.nose))
                      / (2 * w * dt))
            d = np.linalg.norm(b.wrists - a.wrists, axis=1) / (w * dt)
            d = d[~np.isnan(d)]
            if d.size:
                hand.append(float(d.mean()))
        if len(up) < 8:
            return None, "warming up"
        out = {"upper_motion": np.mean(up),
               "posture_tilt": np.mean([s.tilt for s in S]),
               "posture_lean": np.mean([s.width for s in S]) / 1000.0}
        if len(hand) >= 8:
            out["hand_motion"] = np.mean(hand)
        return {k: (float(v), now) for k, v in out.items()}, "tracking"

    def _voice_feats(self, now):
        if not self.avail["voice"]:
            return None, "mic off"
        if self.voice is None or now - self.voice[0] > 4.0:
            return None, "no speech"
        t, d = self.voice
        if not d.get("quality_ok", True):
            return None, "poor audio"
        if d.get("speech_s", 0) < 3.0:
            return None, "no speech"
        out = {k: (d[k], t) for k in VOICE_FAST if k in d}
        for k, (ts, v) in self.slow.items():
            if k in SLOW_MAX_AGE and now - ts <= SLOW_MAX_AGE[k]:
                out[k] = (v, ts)
        return out, "speech"

    # ----------------------------------------------------------------- tick
    def update(self, now):
        with self.lock:
            if not self.running:
                return
            elapsed = now - self.t0
            feats = {}
            for ch, fn in (("face", self._face_feats), ("body", self._body_feats),
                           ("voice", self._voice_feats)):
                res, st = fn(now)
                self.chan_status[ch] = st
                if res:
                    feats.update(res)
            may_freeze = elapsed >= self.cal
            for n, (v, stamp) in feats.items():
                b = self.base[n]
                if not b.ready:
                    b.add(v, stamp, may_freeze)

            scores = {n: self.base[n].score(v) for n, (v, _) in feats.items()
                      if self.base[n].ready}
            chan = {}
            for ch in CHANNEL_WEIGHTS:
                ss = [min(s, FEATURE_CAP) for n, s in scores.items()
                      if FEATURES[n][0] == ch]
                if len(ss) >= 2:
                    chan[ch] = float(np.mean(ss))
            self.chan_scores = chan

            if chan:
                wsum = sum(CHANNEL_WEIGHTS[c] for c in chan)
                raw = 100.0 * sum(CHANNEL_WEIGHTS[c] * s for c, s in chan.items()) / wsum
                self.index = raw if self.index is None else \
                    (1 - EMA_ALPHA) * self.index + EMA_ALPHA * raw
                self.state = "ok"
                top = sorted(((s, n) for n, s in scores.items() if s >= 0.5), reverse=True)[:2]
                self.contribs = [(FEATURES[n][1], FEATURES[n][0]) for _, n in top]
                self.reason = ""
            else:
                self.index = None
                self.contribs = []
                self.state = "calibrating" if elapsed < self.cal else "insufficient"
                if self.chan_status["face"] == "no face" and self.avail["face"]:
                    self.reason = "No face detected - face the camera in good light."
                elif self.avail["voice"] and self.chan_status["voice"] == "no speech":
                    self.reason = "Keep speaking so your voice can be measured."
                elif self.chan_status["voice"] == "poor audio":
                    self.reason = "Audio is too quiet, noisy or clipped."
                else:
                    self.reason = "Still collecting baseline measurements."

    def snapshot(self):
        with self.lock:
            remaining = max(0, int(math.ceil(self.cal - (self._now_hint - self.t0)))) \
                if self.running and hasattr(self, "_now_hint") else 0
            return {
                "running": self.running, "state": self.state,
                "index": self.index, "remaining": remaining,
                "text": interpret(self.state, self.index or 0, self.contribs,
                                  self.reason, remaining),
                "channels": dict(self.chan_status), "scores": dict(self.chan_scores),
                "meta": dict(self.meta), "notes": list(self.notes.values()),
                "avail": dict(self.avail),
            }

    _now_hint = 0.0

    def tick(self, now):
        """update() + remember `now` so snapshot() can show the countdown."""
        self._now_hint = now
        self.update(now)
