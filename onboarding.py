"""First-run dialogs of the PC app, matching the Android app: the AI model download, the privacy note on the first
photo, and the NPU-support request for Snapdragon PCs that GlowJob has no NPU programs for yet."""
import platform
import tkinter as tk
import urllib.parse
import webbrowser
from tkinter import ttk

import licences
import model_download as md
from glowpaths import APP_DIR

MUTED, GOLD = "#b9a3d6", "#ffd15c"
REPO = "vizcraftpl/glowjob"
NPU_LABEL = "npu-request"


def version() -> str:
    try:
        return (APP_DIR / "version.txt").read_text(encoding="utf-8").strip()
    except Exception:
        return "dev"


def _dialog(root, title: str, width: int = 560) -> tuple[tk.Toplevel, ttk.Frame]:
    w = tk.Toplevel(root)
    w.title(f"GlowJob - {title}")
    w.transient(root)
    w.resizable(False, False)
    f = ttk.Frame(w, padding=18)
    f.pack(fill="both", expand=True)
    s = max(1.0, root.winfo_fpixels("1i") / 96)
    f.wrap = int(width * s)
    return w, f


def _centre(w: tk.Toplevel, root):
    w.update_idletasks()
    x = root.winfo_rootx() + (root.winfo_width() - w.winfo_width()) // 2
    y = root.winfo_rooty() + (root.winfo_height() - w.winfo_height()) // 3
    w.geometry(f"+{max(0, x)}+{max(0, y)}")


# ----------------------------------------------------------------------------------------------- privacy
def privacy_note(root) -> None:
    """Once, on the first photo: photos are processed on this PC and never uploaded."""
    if licences.setting("privacy_note_shown"):
        return
    w, f = _dialog(root, "Your photos stay on this PC", 520)
    ttk.Label(f, text="Your photos stay on this PC", style="Title.TLabel").pack(anchor="w", pady=(0, 10))
    ttk.Label(f, text="Every photo - including private and intimate ones, nudes too - is processed right here on your "
                      "PC. Nothing is uploaded, nothing is sent anywhere, and no one else sees it.",
              wraplength=f.wrap, justify="left").pack(anchor="w")
    ttk.Label(f, text="Results are saved only to the output folder you choose. A photo leaves your PC only if you "
                      "share it yourself.", foreground=MUTED, wraplength=f.wrap, justify="left").pack(anchor="w", pady=(10, 0))

    def ok():
        licences.set_setting("privacy_note_shown", True)
        w.destroy()

    ttk.Button(f, text="Got it", style="Accent.TButton", command=ok).pack(anchor="e", pady=(16, 0))
    w.protocol("WM_DELETE_WINDOW", ok)
    _centre(w, root)
    w.grab_set()
    root.wait_window(w)


# ------------------------------------------------------------------------------------------- NPU request
def npu_request_applies() -> bool:
    """A Snapdragon X PC with an NPU, running the CPU set because GlowJob has no NPU programs for its chip."""
    if not md.managed() or not md.chip() or not md.has_npu():
        return False
    try:
        files = md.parse(md.LOCAL_MANIFEST.read_text(encoding="utf-8"))
    except Exception:
        return False
    return md.set_for(files, md.chip(), True) == "cpu"


def issue_url() -> str:
    try:
        import psutil
        ram = f"{psutil.virtual_memory().total / 1e9:.0f} GB"
    except Exception:
        ram = "?"
    cpu = md.cpu_name() or "?"
    title = f"NPU support for {md.chip()} ({cpu.split(' - ')[1] if ' - ' in cpu else cpu})"
    body = "\n".join([
        "GlowJob runs in CPU mode on this PC because there are no NPU programs for its chip yet.",
        "",
        "| | |", "|---|---|",
        f"| Processor | {cpu} |",
        f"| Windows | {platform.platform()} |",
        f"| RAM | {ram} |",
        f"| GlowJob | {version()} |",
        "",
        "_Sent from the app. Add anything else here (optional)._",
    ])
    q = urllib.parse.urlencode({"title": title, "body": body, "labels": NPU_LABEL})
    return f"https://github.com/{REPO}/issues/new?{q}"


def open_npu_request():
    licences.set_setting(f"npu_request_asked_{md.chip()}", True)
    webbrowser.open(issue_url())


def npu_request(root) -> None:
    """Asked once per chip."""
    if not npu_request_applies() or licences.setting(f"npu_request_asked_{md.chip()}"):
        return
    w, f = _dialog(root, "Faster AI backgrounds", 520)
    ttk.Label(f, text="Make GlowJob faster on this PC?", style="Title.TLabel").pack(anchor="w", pady=(0, 10))
    ttk.Label(f, text=f"This PC has a Snapdragon NPU ({md.chip()}), but GlowJob has no NPU programs for it yet, so AI "
                      "backgrounds run on the CPU and take minutes instead of seconds.",
              wraplength=f.wrap, justify="left").pack(anchor="w")
    ttk.Label(f, text="Request them on GitHub: the request is filled in with your processor, Windows version and RAM - "
                      "nothing personal. You need a GitHub account to send it.",
              foreground=MUTED, wraplength=f.wrap, justify="left").pack(anchor="w", pady=(10, 0))
    bar = ttk.Frame(f)
    bar.pack(fill="x", pady=(16, 0))

    def later():
        licences.set_setting(f"npu_request_asked_{md.chip()}", True)
        w.destroy()

    ttk.Button(bar, text="Not now", command=later).pack(side="right")
    ttk.Button(bar, text="Request on GitHub", style="Accent.TButton",
               command=lambda: (open_npu_request(), w.destroy())).pack(side="right", padx=(0, 8))
    w.protocol("WM_DELETE_WINDOW", later)
    _centre(w, root)
    w.grab_set()
    root.wait_window(w)


# --------------------------------------------------------------------------------------------- download
def download_models(root) -> bool:
    """First start (or models missing): downloads this PC's AI models with a progress window. Returns True when
    they are complete; False if the user closed the window (the next start continues where it stopped)."""
    if md.ready():
        return True
    dl = md.Download()
    w, f = _dialog(root, "AI models", 560)
    ttk.Label(f, text="Getting GlowJob ready", style="Title.TLabel").pack(anchor="w", pady=(0, 10))
    ttk.Label(f, text="GlowJob needs its AI models before the first use. They download once (2-3 GB) from "
                      "huggingface.co and stay on this PC; a broken connection continues where it stopped.",
              wraplength=f.wrap, justify="left").pack(anchor="w")
    bar = ttk.Progressbar(f, mode="indeterminate", length=f.wrap)
    bar.pack(fill="x", pady=(14, 4))
    bar.start(12)
    status = ttk.Label(f, text="Connecting…", foreground=MUTED)
    status.pack(anchor="w")
    btns = ttk.Frame(f)
    btns.pack(fill="x", pady=(14, 0))
    result = {"ok": False}

    def close():
        dl.stop()
        w.destroy()

    later = ttk.Button(btns, text="Continue later", command=close)
    later.pack(side="right")
    retry = ttk.Button(btns, text="Try again", style="Accent.TButton")

    def poll():
        if not w.winfo_exists():
            return
        if dl.state == "running":
            if dl.total:
                if str(bar.cget("mode")) != "determinate":
                    bar.stop()
                    bar.configure(mode="determinate", maximum=dl.total)
                bar["value"] = dl.done
                speed = f" · {dl.bps / 1e6:.0f} MB/s" if dl.bps else ""
                status.configure(text=f"{dl.done / 1e9:.1f} of {dl.total / 1e9:.1f} GB{speed} · {dl.file}")
            else:
                status.configure(text=dl.file or "Connecting…")
            w.after(300, poll)
        elif dl.state == "done":
            result["ok"] = True
            w.destroy()
        elif dl.state == "failed":
            bar.stop()
            status.configure(text=f"Download stopped: {dl.error}", foreground="#ff5470")
            retry.pack(side="right", padx=(0, 8))

    def again():
        nonlocal dl
        retry.pack_forget()
        status.configure(foreground=MUTED, text="Connecting…")
        dl = md.Download()
        dl.start()
        w.after(300, poll)

    retry.configure(command=again)
    w.protocol("WM_DELETE_WINDOW", close)
    _centre(w, root)
    dl.start()
    w.after(300, poll)
    w.grab_set()
    root.wait_window(w)
    return result["ok"]
