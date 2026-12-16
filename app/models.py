"""Download (once) and load every pretrained model. Nothing here is trained."""
import shutil
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .config import CFG, MODELS

FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task")
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")
EMO_REPO = "speechbrain/emotion-recognition-wav2vec2-IEMOCAP"
EMO_NAMES = {"neu": "neutral", "ang": "angry", "hap": "happy/excited", "sad": "sad"}

FACE_PATH = MODELS / "face_landmarker.task"
POSE_PATH = MODELS / "pose_landmarker_lite.task"


@dataclass
class Models:
    face_path: Path = None
    pose_path: Path = None
    vad: object = None
    emotion: object = None
    emo_labels: list = None
    whisper: object = None
    device: str = "cpu"
    notes: list = field(default_factory=list)


def download(url: str, dest: Path, log=print) -> Path:
    if dest.exists() and dest.stat().st_size > 100_000:
        return dest
    log(f"Downloading {dest.name} (one time) ...")
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    if tmp.stat().st_size < 100_000:
        tmp.unlink(missing_ok=True)
        raise IOError(f"download of {dest.name} looks incomplete")
    tmp.replace(dest)
    return dest


def load_vad():
    from silero_vad import load_silero_vad      # weights ship inside the pip package
    return load_silero_vad()


def load_emotion(device="cpu"):
    """SpeechBrain wav2vec2 IEMOCAP classifier (Apache-2.0), cached in models/."""
    try:
        from speechbrain.inference.interfaces import foreign_class
    except ImportError:                          # speechbrain < 1.0
        from speechbrain.pretrained.interfaces import foreign_class
    kw = dict(source=EMO_REPO, pymodule_file="custom_interface.py",
              classname="CustomEncoderWav2vec2Classifier",
              savedir=str(MODELS / "speechbrain_emotion"))
    if device != "cpu":
        kw["run_opts"] = {"device": device}
    try:                                         # avoid symlinks (Windows needs admin for them)
        from speechbrain.utils.fetching import LocalStrategy
        kw["local_strategy"] = LocalStrategy.COPY
    except Exception:
        pass
    try:
        clf = foreign_class(**kw)
    except TypeError:
        kw.pop("local_strategy", None)
        clf = foreign_class(**kw)
    try:
        enc = clf.hparams.label_encoder.ind2lab
        labels = [enc[i] for i in range(len(enc))]
    except Exception:
        labels = ["ang", "hap", "neu", "sad"]    # alphabetical order used by the recipe
    return clf, labels


def load_whisper():
    from faster_whisper import WhisperModel
    return WhisperModel(CFG["whisper_model"], device="cpu", compute_type="int8",
                        cpu_threads=2, download_root=str(MODELS / "whisper"))


def load_all(log=print, download_missing=False) -> Models:
    """Load everything that is available. Optional parts fail soft with a note."""
    m = Models()
    if download_missing:
        m.face_path = download(FACE_URL, FACE_PATH, log)
    elif FACE_PATH.exists():
        m.face_path = FACE_PATH
    else:
        raise FileNotFoundError("face_landmarker.task is missing - run install.bat")
    if download_missing:
        try:
            m.pose_path = download(POSE_URL, POSE_PATH, log)
        except Exception as exc:
            m.notes.append(f"Body analysis disabled ({exc})")
    elif POSE_PATH.exists():
        m.pose_path = POSE_PATH
    else:
        m.notes.append("Body analysis disabled (pose model missing)")

    try:
        import torch
        torch.set_num_threads(2)
        if CFG["use_gpu"] and torch.cuda.is_available():
            m.device = "cuda"
    except Exception as exc:
        m.notes.append(f"PyTorch unavailable ({exc}); voice emotion and VAD limited")

    log("Loading voice-activity detector ...")
    try:
        m.vad = load_vad()
    except Exception as exc:
        m.notes.append(f"Silero VAD unavailable, using energy-based speech detection ({exc})")

    log("Loading SpeechBrain emotion model ...")
    try:
        m.emotion, m.emo_labels = load_emotion(m.device)
    except Exception as exc:
        m.notes.append(f"Vocal emotion disabled ({str(exc)[:120]})")

    log("Loading Whisper (timing + language check) ...")
    try:
        m.whisper = load_whisper()
    except Exception as exc:
        m.notes.append(f"Whisper unavailable; language unverified ({str(exc)[:120]})")
    return m
