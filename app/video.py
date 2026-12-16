"""Webcam capture + MediaPipe Face Landmarker / Pose Landmarker in a background thread."""
import os
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from .config import CFG
from .features import FaceExtractor, extract_body

POSE_LINES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 11), (0, 12)]


class VideoWorker(QThread):
    frame_ready = Signal(QImage)
    error = Signal(str)

    def __init__(self, engine, models):
        super().__init__()
        self.engine, self.models = engine, models
        self._halt = False

    def stop(self):
        self._halt = True
        self.wait(5000)

    # ------------------------------------------------------------------
    def _open_camera(self):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        for idx in dict.fromkeys([CFG["camera_index"], 0, 1, 2]):
            for be in backends:
                cap = cv2.VideoCapture(idx, be)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ok, _ = cap.read()
                    if ok:
                        return cap
                cap.release()
        return None

    def _build_landmarkers(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=str(self.models.face_path)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True))
        pose = None
        if self.models.pose_path:
            try:
                pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                    base_options=mpp.BaseOptions(model_asset_path=str(self.models.pose_path)),
                    running_mode=vision.RunningMode.VIDEO, num_poses=1))
            except Exception as exc:
                self.engine.note("pose", f"Body analysis disabled: {str(exc)[:60]}")
        return mp, face, pose

    # ------------------------------------------------------------------
    def run(self):
        try:
            mp, face, pose = self._build_landmarkers()
        except Exception as exc:
            self.error.emit(f"Could not start face tracking: {exc}")
            return
        cap = self._open_camera()
        if cap is None:
            self.error.emit("No webcam could be opened. Close other apps using the camera "
                            "and check Windows Settings > Privacy > Camera.")
            face.close()
            return
        self.engine.set_available(body=pose is not None)
        extractor = FaceExtractor()
        t_start = time.monotonic()
        last_ts, n, fails, load = -1, 0, 0, 0.0
        pose_every = 3
        try:
            while not self._halt:
                ok, frame = cap.read()
                if not ok:
                    fails += 1
                    if fails > 40:
                        self.error.emit("Webcam stopped delivering frames.")
                        break
                    time.sleep(0.03)
                    continue
                fails = 0
                t0 = time.monotonic()
                frame = cv2.flip(frame, 1)                      # mirror view
                if frame.shape[1] > 960:
                    s = 960 / frame.shape[1]
                    frame = cv2.resize(frame, (960, int(frame.shape[0] * s)))
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ts = int((t0 - t_start) * 1000)
                ts = ts if ts > last_ts else last_ts + 1
                last_ts = ts

                bright = float(rgb[::8, ::8].mean())
                self.engine.note("light", "Low light - face tracking may be unreliable"
                                 if bright < 45 else
                                 ("Image is overexposed" if bright > 235 else None))

                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                disp = rgb.copy()
                fres = face.detect_for_video(mp_img, ts)
                sample = extractor.extract(fres, t0)
                if sample is not None:
                    self.engine.push_face(sample)
                    pts = np.array([(l.x * w, l.y * h) for l in fres.face_landmarks[0]])
                    xs = pts[:, 0].astype(int).clip(0, w - 2)
                    ys = pts[:, 1].astype(int).clip(0, h - 2)
                    for dx, dy in ((0, 0), (1, 0), (0, 1)):
                        disp[ys + dy, xs + dx] = (0, 230, 200)

                if pose is not None and n % pose_every == 0:
                    pres = pose.detect_for_video(mp_img, ts)
                    body = extract_body(pres, t0, w, h)
                    if body is not None:
                        self.engine.push_body(body)
                        L = pres.pose_landmarks[0]
                        for a, b in POSE_LINES:
                            if min(L[a].visibility or 0, L[b].visibility or 0) > 0.5:
                                cv2.line(disp, (int(L[a].x * w), int(L[a].y * h)),
                                         (int(L[b].x * w), int(L[b].y * h)), (255, 180, 60), 2)
                n += 1

                img = QImage(disp.data, w, h, 3 * w, QImage.Format_RGB888).copy()
                self.frame_ready.emit(img)

                # adapt to slow CPUs: do pose less often when the loop is heavy
                load = 0.9 * load + 0.1 * (time.monotonic() - t0)
                pose_every = 6 if load > 0.06 else 3
        finally:
            cap.release()
            face.close()
            if pose is not None:
                pose.close()
