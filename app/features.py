"""Turn raw MediaPipe results into the measurable samples the engine uses."""
import math

import numpy as np

from .engine import BodySample, FaceSample

_MOUTH_PREFIX = ("mouth", "jaw", "tongue", "cheekPuff")
_EYE_PREFIX = ("eyeBlink", "eyeLook")


class FaceExtractor:
    """478 landmarks + 52 blendshapes + facial transform matrix -> FaceSample."""

    def __init__(self):
        self.names = None

    def _setup(self, cats):
        self.names = [c.category_name for c in cats]
        self.i_mouth = [i for i, n in enumerate(self.names) if n.startswith(_MOUTH_PREFIX)]
        self.i_expr = [i for i, n in enumerate(self.names)
                       if not n.startswith(_MOUTH_PREFIX + _EYE_PREFIX) and n != "_neutral"]
        self.ix = {n: i for i, n in enumerate(self.names)}

    @staticmethod
    def head_angles(matrix) -> np.ndarray:
        R = np.asarray(matrix, dtype=np.float64)[:3, :3]
        R = R / (np.linalg.norm(R[:, 0]) + 1e-9)          # remove uniform scale
        sy = math.hypot(R[0, 0], R[1, 0])
        pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        yaw = math.degrees(math.atan2(-R[2, 0], sy))
        roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        return np.array([yaw, pitch, roll])

    def extract(self, res, t):
        if not res.face_blendshapes or not res.face_landmarks:
            return None
        cats = res.face_blendshapes[0]
        if self.names is None:
            self._setup(cats)
        v = np.fromiter((c.score for c in cats), dtype=np.float32, count=len(cats))
        g = lambda n: float(v[self.ix[n]]) if n in self.ix else 0.0
        gaze_left = g("eyeLookOutLeft") + g("eyeLookInRight")     # toward subject's left
        gaze_right = g("eyeLookInLeft") + g("eyeLookOutRight")
        gx = (gaze_left - gaze_right) / 2
        gy = (g("eyeLookUpLeft") + g("eyeLookUpRight")
              - g("eyeLookDownLeft") - g("eyeLookDownRight")) / 2
        head = (self.head_angles(res.facial_transformation_matrixes[0])
                if res.facial_transformation_matrixes else np.zeros(3))
        return FaceSample(
            t=t, expr=v[self.i_expr], mouth=v[self.i_mouth], head=head,
            gaze=np.array([gx, gy]),
            blink=(g("eyeBlinkLeft") + g("eyeBlinkRight")) / 2,
            smile=(g("mouthSmileLeft") + g("mouthSmileRight")) / 2)


NOSE, L_SH, R_SH, L_WR, R_WR = 0, 11, 12, 15, 16


def extract_body(res, t, w, h):
    """Pose landmarks -> BodySample, or None when shoulders are not clearly visible
    (body analysis then simply stays off - e.g. when only the face is framed)."""
    if not res.pose_landmarks:
        return None
    L = res.pose_landmarks[0]

    def pt(i):
        return np.array([L[i].x * w, L[i].y * h])

    def ok(i, thr=0.6):
        lm = L[i]
        return (getattr(lm, "visibility", 1.0) or 0) >= thr and 0 <= lm.x <= 1 and 0 <= lm.y <= 1

    if not (ok(L_SH) and ok(R_SH) and ok(NOSE)):
        return None
    ls, rs = pt(L_SH), pt(R_SH)
    width = float(np.linalg.norm(ls - rs))
    if width < 0.08 * w:                 # too small / too far away to measure reliably
        return None
    wr = np.full((2, 2), np.nan)
    for k, i in enumerate((L_WR, R_WR)):
        if ok(i, 0.5):
            wr[k] = pt(i)
    dx, dy = ls[0] - rs[0], ls[1] - rs[1]
    return BodySample(t=t, mid=(ls + rs) / 2, width=width,
                      tilt=math.degrees(math.atan2(dy, abs(dx) + 1e-9)),
                      nose=pt(NOSE), wrists=wr)
