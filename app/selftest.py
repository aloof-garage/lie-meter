"""Quick hardware + model check:  python -m app.selftest

Opens the webcam and microphone for a few seconds, runs each pretrained model
once, and prints PASS / FAIL / SKIP per component. Nothing is saved.
"""
import time

import numpy as np

from . import config

config.go_offline() if config.SETUP_MARKER.exists() else None
results = []


def check(name, fn):
    try:
        out = fn()
        results.append((name, "PASS", out or ""))
    except ModuleNotFoundError as exc:
        results.append((name, "SKIP", f"not installed: {exc.name}"))
    except Exception as exc:
        results.append((name, "FAIL", str(exc)[:160]))


def webcam():
    import cv2
    cap = cv2.VideoCapture(config.CFG["camera_index"], cv2.CAP_DSHOW if __import__("os").name == "nt" else 0)
    ok, frame = cap.read()
    cap.release()
    assert ok, "no frame from camera"
    webcam.frame = frame
    return f"{frame.shape[1]}x{frame.shape[0]}, mean brightness {frame.mean():.0f}"


def face_and_pose():
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    from . import models
    rgb = cv2.cvtColor(webcam.frame, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(models.FACE_PATH)),
        output_face_blendshapes=True))
    r = lm.detect(img)
    face = (f"{len(r.face_landmarks[0])} landmarks, {len(r.face_blendshapes[0])} blendshapes"
            if r.face_landmarks else "no face found (check lighting / framing)")
    lm.close()
    pl = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(models.POSE_PATH))))
    pr = pl.detect(img)
    pl.close()
    return f"face: {face}; pose: {'body visible' if pr.pose_landmarks else 'body not in frame (OK)'}"


def microphone():
    import sounddevice as sd
    rec = sd.rec(int(1.5 * 16000), samplerate=16000, channels=1, dtype="float32")
    sd.wait()
    microphone.audio = rec[:, 0]
    return f"peak level {np.abs(rec).max():.3f}"


def acoustic_features():
    from .audio import pause_metrics, pitch_stats
    t = np.arange(16000 * 4) / 16000
    y = (0.3 * np.sin(2 * np.pi * 140 * t) * (np.sin(2 * np.pi * 3 * t) > -0.2)).astype(np.float32)
    flags = np.abs(y[:len(y) // 512 * 512].reshape(-1, 512)).max(axis=1) > 0.05
    pm = pause_metrics(flags)
    ps = pitch_stats(y)
    assert ps and 130 < ps["pitch_median"] < 150, ps
    return f"pitch {ps['pitch_median']:.0f} Hz on a 140 Hz test tone; speech ratio {pm['speech_ratio']:.2f}"


def vad():
    import torch
    from . import models
    m = models.load_vad()
    return f"silero prob on silence = {float(m(torch.zeros(512), 16000)):.3f}"


def emotion():
    import torch
    from . import models
    clf, labels = models.load_emotion("cpu")
    with torch.inference_mode():
        out = clf.classify_batch(torch.randn(1, 32000) * 0.01)
    return f"labels {labels}, output shape {tuple(out[0].shape)}"


def whisper():
    from . import models
    w = models.load_whisper()
    segs, info = w.transcribe(np.zeros(16000, np.float32), beam_size=1)
    list(segs)
    return f"model '{config.CFG['whisper_model']}' loaded"


if __name__ == "__main__":
    for n, f in [("Webcam", webcam), ("MediaPipe face + pose", face_and_pose),
                 ("Microphone", microphone), ("Acoustic features (librosa/scipy)", acoustic_features),
                 ("Silero VAD", vad), ("SpeechBrain emotion", emotion), ("Faster-Whisper", whisper)]:
        check(n, f)
    print()
    for n, s, d in results:
        print(f"[{s}] {n}: {d}")
    time.sleep(0.1)
