"""GlowJob's licence, the model licences, and the user's acceptance of the CreativeML OpenRAIL-M use restrictions
(the licence of the AI background models requires every user to be bound by them).

Texts: LICENSE + NOTICE (GlowJob itself) and packaging/licenses/ (the models; the same folder ships with the models
and in the Android app). Acceptance is stored per user: %APPDATA%\\GlowJob\\settings.json on Windows,
~/.config/glowjob/settings.json elsewhere.
"""
import json
import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from glowpaths import APP_DIR as BASE_DIR   # noqa: E402  (program files: LICENSE, NOTICE, packaging/licenses)
LIC_DIR = BASE_DIR / "packaging" / "licenses"
TERMS_VERSION = 1   # raise when the terms change: everyone is asked again

BG, FG, MUTED, GOLD = "#211334", "#e5e4e6", "#b9a3d6", "#ffd15c"


def settings_path() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "GlowJob"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "glowjob"
    return base / "settings.json"


def _settings() -> dict:
    try:
        return json.loads(settings_path().read_text(encoding="utf-8"))
    except Exception:
        return {}


def setting(key: str, default=None):
    return _settings().get(key, default)


def set_setting(key: str, value):
    s = _settings()
    s[key] = value
    p = settings_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(s, indent=2), encoding="utf-8")


def terms_accepted() -> bool:
    return int(setting("terms_accepted", 0)) >= TERMS_VERSION


def accept_terms():
    set_setting("terms_accepted", TERMS_VERSION)


def read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return f"({path.name} not found)"


def restrictions_from(licence: str) -> str:
    """The use restrictions, word for word from the licence (Attachment A)."""
    return licence.partition("Attachment A")[2].partition("Use Restrictions")[2].strip()


def documents() -> list[tuple[str, Path]]:
    """(title, file) for the Licences window: GlowJob's own licence first, then the models."""
    docs = [("GlowJob licence and components", BASE_DIR / "NOTICE"),
            ("Apache License 2.0 (GlowJob)", BASE_DIR / "LICENSE"),
            ("AI models: sources, changes, use restrictions", LIC_DIR / "MODEL_NOTICES.txt"),
            ("CreativeML OpenRAIL-M", LIC_DIR / "CreativeML-OpenRAIL-M.txt")]
    shown = {p.name for _, p in docs}
    for p in sorted(LIC_DIR.glob("*.txt")):
        if p.name not in shown:
            docs.append((p.stem.replace("_", " "), p))
    return docs


def _size(w: tk.Misc, width: int, height: int) -> str:
    """Window size in 100 %-scale pixels -> geometry at the display's scale (2x at 200 %), capped to the screen."""
    s = max(1.0, w.winfo_fpixels("1i") / 96)
    return f"{min(int(width * s), w.winfo_screenwidth() - 40)}x{min(int(height * s), w.winfo_screenheight() - 80)}"


def _text_box(parent, wrap: str, mono: bool) -> tk.Text:
    font = ("Cascadia Mono", 9) if mono else ("Segoe UI Variable Text", 10)
    return tk.Text(parent, wrap=wrap, font=font, relief="flat", bg=BG, fg=FG, padx=10, pady=8,
                   insertbackground=FG, highlightthickness=0)


def _scrolled(parent, wrap="word", mono=False) -> tk.Text:
    frame = ttk.Frame(parent)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)
    t = _text_box(frame, wrap, mono)
    t.grid(row=0, column=0, sticky="nsew")
    sy = ttk.Scrollbar(frame, orient="vertical", command=t.yview)
    sy.grid(row=0, column=1, sticky="ns")
    t.configure(yscrollcommand=sy.set)
    if wrap == "none":
        sx = ttk.Scrollbar(frame, orient="horizontal", command=t.xview)
        sx.grid(row=1, column=0, sticky="ew")
        t.configure(xscrollcommand=sx.set)
    t.frame = frame
    return t


def show_licences(root: tk.Misc, select: int = 0) -> tk.Toplevel:
    """Window with every licence text: list on the left, text on the right."""
    existing = getattr(root, "_licences_win", None)
    if existing is not None and existing.winfo_exists():
        existing.lift()
        return existing
    w = root._licences_win = tk.Toplevel(root)
    w.title("GlowJob - Licences")
    w.transient(root)
    w.geometry(_size(w, 1100, 680))
    f = ttk.Frame(w, padding=12)
    f.pack(fill="both", expand=True)
    f.columnconfigure(1, weight=1)
    f.rowconfigure(1, weight=1)
    ttk.Label(f, text="GlowJob's own licence, the software it includes, and the AI models it uses with their "
                      "licences.", style="Muted.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
    docs = documents()
    lb = tk.Listbox(f, activestyle="none", exportselection=False, relief="flat", bg=BG, fg=FG, highlightthickness=0,
                    selectbackground="#5a2f86", selectforeground=GOLD, font=("Segoe UI Variable Text", 10), width=38)
    for title, _ in docs:
        lb.insert("end", title)
    lb.grid(row=1, column=0, sticky="nsw", padx=(0, 10))
    holder = ttk.Frame(f)
    holder.grid(row=1, column=1, sticky="nsew")
    holder.columnconfigure(0, weight=1)
    holder.rowconfigure(0, weight=1)

    def show(i: int):
        for c in holder.winfo_children():
            c.destroy()
        path = docs[i][1]
        table = path.name.endswith("NOTICES.txt") or path.name == "NOTICE"   # column layout: no wrapping
        t = _scrolled(holder, wrap="none" if table else "word", mono=table)
        t.frame.grid(row=0, column=0, sticky="nsew")
        t.insert("1.0", read(path))
        t.configure(state="disabled")

    lb.bind("<<ListboxSelect>>", lambda e: lb.curselection() and show(lb.curselection()[0]))
    lb.selection_set(select)
    show(select)
    ttk.Button(f, text="Close", command=w.destroy).grid(row=2, column=1, sticky="e", pady=(10, 0))
    w.bind("<Escape>", lambda e: w.destroy())
    return w


def ask_terms(root: tk.Tk) -> bool:
    """First start (and after the terms change): the use restrictions, until the user agrees. Returns False if the
    user quits instead."""
    if terms_accepted():
        return True
    result = {"ok": False}
    w = tk.Toplevel(root)
    w.title("GlowJob - Before you start")
    w.transient(root)
    w.geometry(_size(w, 640, 560))
    f = ttk.Frame(w, padding=16)
    f.pack(fill="both", expand=True)
    f.columnconfigure(0, weight=1)
    f.rowconfigure(1, weight=1)
    ttk.Label(f, text="Before you start", style="Title.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 8))
    t = _scrolled(f)
    t.frame.grid(row=1, column=0, sticky="nsew")
    t.tag_configure("muted", foreground=MUTED)
    t.insert("end", "GlowJob's AI backgrounds use IC-Light and Realistic Vision 5.1, licensed under the CreativeML "
                    "OpenRAIL-M licence. By using GlowJob you agree to its use restrictions:\n\n")
    t.insert("end", restrictions_from(read(LIC_DIR / "CreativeML-OpenRAIL-M.txt")) + "\n\n", "muted")
    t.insert("end", "You are responsible for the pictures you make with GlowJob. GlowJob itself is © 2026 Vizcraft.pl "
                    "Jacek Jabłonowski, licensed under the Apache License 2.0 and provided as is, without warranty. "
                    "All licences: Licences in the top bar.")
    t.configure(state="disabled")
    bar = ttk.Frame(f)
    bar.grid(row=2, column=0, sticky="ew", pady=(12, 0))

    def agree():
        accept_terms()
        result["ok"] = True
        w.destroy()

    ttk.Button(bar, text="Licences…", command=lambda: show_licences(w)).pack(side="left")
    ttk.Button(bar, text="Quit", command=w.destroy).pack(side="right")
    ttk.Button(bar, text="I agree", style="Accent.TButton", command=agree).pack(side="right", padx=(0, 8))
    w.protocol("WM_DELETE_WINDOW", w.destroy)   # closing it = not agreeing (and no Enter shortcut: agreeing is a click)
    w.grab_set()
    w.focus_set()
    root.wait_window(w)
    return result["ok"]
