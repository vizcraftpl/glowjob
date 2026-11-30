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


def _use_system_certificates():
    """Linux packages: HTTPS trusts this distribution's CA certificates. The bundled OpenSSL comes from the Ubuntu
    build machine and only looks in Ubuntu's places, so on Fedora, Arch, openSUSE... certificate checks failed and
    the model download stopped with CERTIFICATE_VERIFY_FAILED. SSL_CERT_FILE / SSL_CERT_DIR set by the user win."""
    if not FROZEN or sys.platform != "linux" or os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
        return
    for f in ("/etc/ssl/certs/ca-certificates.crt",                 # Debian, Ubuntu, Arch, Gentoo
              "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",  # Fedora, RHEL, CentOS
              "/etc/pki/tls/certs/ca-bundle.crt",                   # older Fedora / RHEL
              "/etc/ssl/ca-bundle.pem",                             # openSUSE
              "/etc/ssl/cert.pem"):                                 # Alpine, others
        if os.path.isfile(f):
            os.environ["SSL_CERT_FILE"] = f
            return
    try:   # no system bundle found: Mozilla's list, shipped with the app
        import certifi
        os.environ["SSL_CERT_FILE"] = certifi.where()
    except ImportError:
        pass


_use_system_certificates()
# program files: code, theme, icon, licences, tools/realesrgan
APP_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))


def _user_data() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "GlowJob"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "glowjob"


def ascii_path(p: Path, create: bool = False) -> Path:
    """Windows: the folder's short 8.3 form (C:\\Users\\MATSJA~1\\...) when the path has non-ASCII characters.
    ONNX Runtime's QNN plugin can't load from - or open NPU programs in - such a path ("No mapping for the Unicode
    character exists in the target multi-byte code page"), e.g. under a user name like Jabłonowski."""
    if sys.platform != "win32" or str(p).isascii():
        return p
    try:
        if create:
            p.mkdir(parents=True, exist_ok=True)
        import ctypes
        n = ctypes.windll.kernel32.GetShortPathNameW(str(p), None, 0)
        if n:
            buf = ctypes.create_unicode_buffer(n)
            if ctypes.windll.kernel32.GetShortPathNameW(str(p), buf, n) and buf.value.isascii():
                return Path(buf.value)
    except Exception:
        pass
    return p   # no 8.3 names on this drive: the NPU may not load (logged); the CPU still works


DATA_DIR = ascii_path(_user_data(), create=True) if FROZEN else APP_DIR
MODELS_DIR = ascii_path(Path(os.environ["GLOWJOB_MODELS"]) if os.environ.get("GLOWJOB_MODELS") else DATA_DIR / "models",
                        create=True)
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
