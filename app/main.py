"""Entry point:  python -m app.main"""
import importlib.util
import sys

from . import config

REQUIRED = {"PySide6": "PySide6", "cv2": "opencv-contrib-python",
            "numpy": "numpy", "scipy": "scipy", "mediapipe": "mediapipe"}
OPTIONAL = {"sounddevice": "voice capture", "librosa": "pitch analysis",
            "torch": "VAD / emotion", "speechbrain": "vocal emotion",
            "silero_vad": "speech detection", "faster_whisper": "speech timing + language check"}


def check_dependencies() -> bool:
    missing = [pip for mod, pip in REQUIRED.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print("Missing required packages:", ", ".join(missing))
        print("Run install.bat first.")
        return False
    for mod, what in OPTIONAL.items():
        if importlib.util.find_spec(mod) is None:
            print(f"[warn] optional package '{mod}' not installed - {what} will be disabled")
    return True


def main() -> int:
    if not check_dependencies():
        input("Press Enter to close...")
        return 1

    if not config.SETUP_MARKER.exists():              # first launch
        from .setup_models import run_setup
        if not run_setup():
            input("Press Enter to close...")
            return 1
    config.go_offline()                               # from now on: no network for ML libs

    from PySide6.QtWidgets import QApplication
    from .ui import MainWindow
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
