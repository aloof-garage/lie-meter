"""Paths, settings and privacy-related environment flags.

Import this module BEFORE torch / speechbrain / huggingface_hub so that the
cache locations and telemetry switches below take effect.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
SETUP_MARKER = MODELS / "setup_ok.json"

# Keep every model cache inside the project folder; never phone home.
os.environ.setdefault("HF_HOME", str(MODELS / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")

DEFAULTS = {
    "camera_index": 0,
    "preview_on_launch": False,   # False = camera stays off until START ANALYSIS (privacy)
    "use_gpu": True,              # only used for the PyTorch emotion model, if CUDA exists
    "whisper_model": "base",      # multilingual; "tiny" is lighter, "small" is more accurate
    "assume_english": False,      # True = run vocal emotion even if language is unverified
    "calibration_seconds": 15,
}


def load_config() -> dict:
    cfg = dict(DEFAULTS)
    path = ROOT / "config.json"
    if path.exists():
        try:
            cfg.update(json.loads(path.read_text(encoding="utf-8")))
        except Exception as exc:  # malformed user file must not crash the app
            print(f"[config] ignoring config.json: {exc}")
    return cfg


CFG = load_config()


def go_offline() -> None:
    """After the one-time download, forbid all network access by the ML libraries."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
