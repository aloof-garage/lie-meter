"""One-time download + verification of every pretrained model.

Run by install.bat, or automatically on first launch.  Afterwards the app is
forced into offline mode (HF_HUB_OFFLINE=1) and never touches the network.
"""
import json
import sys
import time

import numpy as np

from . import config, models


def run_setup(log=print) -> bool:
    log("=== First-time setup: downloading pretrained models (needs internet once) ===")
    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "ok": [], "failed": {}}

    def attempt(name, fn, required=False):
        try:
            fn()
            report["ok"].append(name)
            log(f"  [ OK ] {name}")
        except Exception as exc:
            report["failed"][name] = str(exc)[:300]
            log(f"  [FAIL] {name}: {str(exc)[:200]}" + ("  (REQUIRED)" if required else ""))
            return False
        return True

    def face():
        p = models.download(models.FACE_URL, models.FACE_PATH, log)
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=str(p)),
            running_mode=vision.RunningMode.IMAGE, output_face_blendshapes=True))
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((240, 320, 3), np.uint8))
        lm.detect(img)
        lm.close()

    def pose():
        p = models.download(models.POSE_URL, models.POSE_PATH, log)
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=str(p)),
            running_mode=vision.RunningMode.IMAGE))
        lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((240, 320, 3), np.uint8)))
        lm.close()

    def vad():
        m = models.load_vad()
        import torch
        m(torch.zeros(512), 16000)

    def emotion():
        import torch
        clf, labels = models.load_emotion("cpu")
        with torch.inference_mode():
            clf.classify_batch(torch.randn(1, 16000) * 0.01)
        log(f"       emotion labels: {labels}")

    def whisper():
        w = models.load_whisper()
        segs, _ = w.transcribe(np.zeros(16000, np.float32), beam_size=1)
        list(segs)

    face_ok = attempt("MediaPipe Face Landmarker", face, required=True)
    attempt("MediaPipe Pose Landmarker (optional)", pose)
    attempt("Silero VAD (optional)", vad)
    attempt("SpeechBrain wav2vec2 emotion model (optional)", emotion)
    attempt("Faster-Whisper multilingual (optional)", whisper)

    if face_ok:
        config.SETUP_MARKER.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if report["failed"]:
            log("\nSetup finished with optional modules missing; those features stay off.\n"
                "Run install.bat again with internet to retry them.")
        else:
            log("\nAll models downloaded and verified. The app now works fully offline.")
    else:
        log("\nThe required face model is unavailable - check your internet connection.")
    return face_ok


if __name__ == "__main__":
    sys.exit(0 if run_setup() else 1)
