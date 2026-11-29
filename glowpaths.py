"""Where GlowJob's files live.

From a source checkout everything stays next to the code (models/ in the repository). The installed app (frozen with
PyInstaller) keeps its program files read-only in the install folder and the user's data in the user profile:
  Windows: %LOCALAPPDATA%\\GlowJob\\models        Linux: ~/.local/share/glowjob/models
GLOWJOB_MODELS overrides the models folder.
"""
import os
import sys
from pathlib import Path

FROZEN = bool(getattr(sys, "frozen", False))
# program files: code, theme, icon, licences, tools/realesrgan
APP_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))


def _user_data() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "GlowJob"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "glowjob"


DATA_DIR = _user_data() if FROZEN else APP_DIR
MODELS_DIR = Path(os.environ["GLOWJOB_MODELS"]) if os.environ.get("GLOWJOB_MODELS") else DATA_DIR / "models"
TOOLS_DIR = APP_DIR / "tools"


def pictures_dir() -> Path:
    """The user's Pictures folder (Windows: the real one, even if moved to OneDrive)."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            buf = ctypes.c_wchar_p()
            guid = ctypes.c_byte * 16
            # FOLDERID_Pictures {33E28130-4E1E-4676-835A-98395C3BC3BB}
            fid = guid(*bytes.fromhex("3081e2331e4e7646835a98395c3bc3bb"))
            if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(fid), 0, None, ctypes.byref(buf)) == 0:
                p = Path(buf.value)
                ctypes.windll.ole32.CoTaskMemFree(buf)
                return p
        except Exception:
            pass
    return Path.home() / "Pictures"


# where the file list starts and where results go
DEFAULT_INPUT = pictures_dir() if FROZEN else APP_DIR / "ph"
DEFAULT_OUTPUT = pictures_dir() / "GlowJob" if FROZEN else APP_DIR / "output"
