"""Run:  python -m tests.test_engine   (needs only numpy)

Uses synthetic *measurements* (not fake predictions) to verify the engine's
behaviour: calibration, inconclusive states, deviation scoring, missing data,
and that a single extreme feature cannot dominate.
"""
import numpy as np

from app.engine import (BodySample, Engine, FaceSample, FEATURES)

rng = np.random.default_rng(0)


def face_sample(t, amp=1.0, head=1.0, speaking=True):
    return FaceSample(
        t=t,
        expr=np.clip(0.2 + rng.normal(0, 0.01 * amp, 40), 0, 1).astype(np.float32),
        mouth=np.clip(0.2 + rng.normal(0, 0.02 * amp, 12), 0, 1).astype(np.float32),
        head=np.array([5, 3, 1.0]) + rng.normal(0, 0.15 * head, 3),
        gaze=rng.normal(0, 0.01 * amp, 2),
        blink=0.05 + (0.9 if (int(t * 30) % 100 == 0) else 0.0),
        smile=0.2 + rng.normal(0, 0.01),
        speaking=speaking)


def body_sample(t, amp=1.0):
    return BodySample(t=t, mid=np.array([480, 400.0]) + rng.normal(0, 0.5 * amp, 2),
                      width=300 + rng.normal(0, 0.5), tilt=2 + rng.normal(0, 0.2),
                      nose=np.array([480, 250.0]) + rng.normal(0, 0.5 * amp, 2),
                      wrists=np.full((2, 2), np.nan))


def voice_dict(t, shift=0.0):
    return {"speech_s": 6.0, "quality_ok": True,
            "pause_rate": 10 + rng.normal(0, 0.8) + 30 * shift,
            "mean_pause": 0.4 + rng.normal(0, 0.03) + 0.6 * shift,
            "speech_ratio": 0.8 + rng.normal(0, 0.02) - 0.3 * shift,
            "syl_rate": 4.0 + rng.normal(0, 0.1) + 2 * shift,
            "rms_db_mean": -30 + rng.normal(0, 0.5) + 6 * shift,
            "rms_db_std": 6 + rng.normal(0, 0.3)}


def drive(eng, t_from, t_to, face_amp=1.0, head=1.0, shift=0.0, with_face=True,
          with_voice=True, with_body=True):
    t = t_from
    nxt_tick = t_from
    nxt_voice = t_from
    while t < t_to:
        if with_face:
            eng.push_face(face_sample(t, face_amp, head))
        if with_body and int(t * 30) % 3 == 0:
            eng.push_body(body_sample(t, face_amp))
        if with_voice and t >= nxt_voice:
            eng.push_voice(t, voice_dict(t, shift))
            eng.push_slow(t, {"pitch_median": 120 + rng.normal(0, 1) + 40 * shift,
                              "pitch_std": 2 + rng.normal(0, 0.1) + 2 * shift})
            nxt_voice += 1.0
        if t >= nxt_tick:
            eng.tick(t)
            nxt_tick += 0.5
        t += 1 / 30


def test_idle_and_calibrating():
    e = Engine(15)
    assert e.snapshot()["state"] == "idle" and e.snapshot()["index"] is None
    e.start(0.0)
    drive(e, 0.0, 8.0)
    s = e.snapshot()
    assert s["state"] == "calibrating" and s["index"] is None, s


def test_baseline_then_low_index():
    e = Engine(15)
    e.start(0.0)
    drive(e, 0.0, 30.0)
    s = e.snapshot()
    assert s["state"] == "ok", s
    assert s["index"] < 25, s["index"]


def test_deviation_raises_index():
    e = Engine(15)
    e.start(0.0)
    drive(e, 0.0, 20.0)
    low = e.snapshot()["index"]
    drive(e, 20.0, 40.0, face_amp=12, head=25, shift=1.0)
    high = e.snapshot()["index"]
    assert high > low + 30, (low, high)
    assert 0 <= high <= 100


def test_missing_face_is_inconclusive_not_fabricated():
    e = Engine(15)
    e.start(0.0)
    drive(e, 0.0, 20.0)
    drive(e, 20.0, 40.0, with_face=False, with_voice=False, with_body=False)
    s = e.snapshot()
    assert s["state"] == "insufficient" and s["index"] is None, s
    assert "No face" in s["text"]


def test_voice_only_when_camera_missing():
    e = Engine(15)
    e.start(0.0, face=False, body=False)
    drive(e, 0.0, 30.0, with_face=False, with_body=False)
    s = e.snapshot()
    assert s["state"] == "ok" and set(s["scores"]) == {"voice"}, s


def test_single_feature_cannot_dominate():
    e = Engine(15)
    e.start(0.0)
    drive(e, 0.0, 20.0)
    # only head movement explodes; everything else stays at baseline
    drive(e, 20.0, 40.0, head=500)
    s = e.snapshot()
    assert s["index"] < 40, s["index"]


def test_no_speech_means_voice_unavailable():
    e = Engine(15)
    e.start(0.0)
    drive(e, 0.0, 30.0)
    drive(e, 30.0, 45.0, with_voice=False)
    assert e.snapshot()["channels"]["voice"] == "no speech"


def test_stop_resets():
    e = Engine(15)
    e.start(0.0)
    drive(e, 0.0, 30.0)
    e.stop()
    s = e.snapshot()
    assert not s["running"] and s["index"] is None and s["state"] == "idle"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print(f"{len(FEATURES)} features defined; all engine tests passed.")
