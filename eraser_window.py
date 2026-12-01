"""Object eraser window: paint over what should go, press Erase, keep going on the result, Save.

Opened by gui.py for the selected photo when the Eraser mode is run. Brush: left mouse paints, right mouse (or
Shift + left) un-paints, mouse wheel or [ ] changes the size, Ctrl+Z undoes a stroke. The work runs in a thread
through edit_photo.process_image(mode="erase") so the main window's bars and log show it as for any mode.
"""
from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageDraw, ImageOps

TINT = (255, 46, 166)   # the theme's pink, over what will be erased


class EraserWindow(tk.Toplevel):
    def __init__(self, app, src: Path, out_path: Path, colors: dict, scale: float = 1.0):
        super().__init__(app.root)
        self.app, self.src, self.out_path, self.c, self.s = app, Path(src), Path(out_path), colors, scale
        self.title(f"Eraser · {self.src.name}")
        self.configure(bg=colors["bg"])
        self.geometry(f"{int(1100 * scale)}x{int(800 * scale)}")
        self.minsize(int(600 * scale), int(450 * scale))

        with Image.open(self.src) as im:
            im = ImageOps.exif_transpose(im)
            self.alpha = im.getchannel("A") if im.mode in ("RGBA", "LA") else None
            self.image = im.convert("RGB")
        self.history: list[Image.Image] = []   # earlier results (Undo erase)
        self.strokes: list[tuple[list[tuple[float, float]], float, bool]] = []   # (points, radius, paint?) in image px
        self.cur = None
        self.busy = False
        self.saved: str | None = None
        self.brush = tk.DoubleVar(value=0.03)   # radius as a share of the image's long side
        self.view = None   # (k, ox, oy): image px -> canvas px
        self._pending = None

        self._build()
        self.bind("<Control-z>", lambda e: self.undo())
        self.bind("<bracketleft>", lambda e: self._resize_brush(1 / 1.2))
        self.bind("<bracketright>", lambda e: self._resize_brush(1.2))
        self.bind("<Escape>", lambda e: self.close())
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(50, self.redraw)
        self.focus_set()

    # ------------------------------------------------------------------ UI
    def _build(self):
        bar = ttk.Frame(self, padding=(10, 8))
        bar.pack(side="top", fill="x")
        ttk.Label(bar, text="Paint over what should go").pack(side="left")
        ttk.Label(bar, text="  Brush").pack(side="left", padx=(16, 4))
        sc = ttk.Scale(bar, from_=0.005, to=0.12, variable=self.brush, length=int(160 * self.s),
                       command=lambda _v: self._cursor_redraw())
        sc.pack(side="left")
        self.undo_btn = ttk.Button(bar, text="Undo", command=self.undo)
        self.undo_btn.pack(side="left", padx=(16, 4))
        self.clear_btn = ttk.Button(bar, text="Clear", command=self.clear)
        self.clear_btn.pack(side="left", padx=4)
        self.save_btn = ttk.Button(bar, text="Save", command=self.save)
        self.save_btn.pack(side="right", padx=(6, 0))
        self.erase_btn = ttk.Button(bar, text="Erase", style="Accent.TButton", command=self.erase)
        self.erase_btn.pack(side="right", padx=(6, 0))
        self.status = ttk.Label(self, text="Left: paint · Right: un-paint · Wheel: brush size · Ctrl+Z: undo",
                                foreground=self.c["muted"], padding=(10, 0, 10, 6))
        self.status.pack(side="bottom", fill="x")
        self.cv = tk.Canvas(self, bg=self.c["deep"], highlightthickness=0, bd=0, cursor="none")
        self.cv.pack(fill="both", expand=True, padx=10, pady=(0, 6))
        self.cv.bind("<Configure>", lambda e: self.redraw())
        for b, paint in (("<ButtonPress-1>", True), ("<ButtonPress-3>", False), ("<Shift-ButtonPress-1>", False)):
            self.cv.bind(b, lambda e, p=paint: self._start(e, p))
        for b in ("<B1-Motion>", "<B3-Motion>"):
            self.cv.bind(b, self._move)
        for b in ("<ButtonRelease-1>", "<ButtonRelease-3>"):
            self.cv.bind(b, self._end)
        self.cv.bind("<Motion>", self._hover)
        self.cv.bind("<Leave>", lambda e: self.cv.delete("cursor"))
        self.cv.bind("<MouseWheel>", lambda e: self._resize_brush(1.15 if e.delta > 0 else 1 / 1.15))
        self.cv.bind("<Button-4>", lambda e: self._resize_brush(1.15))
        self.cv.bind("<Button-5>", lambda e: self._resize_brush(1 / 1.15))
        self._update_buttons()

    def _update_buttons(self):
        idle = not self.busy
        for b, on in ((self.erase_btn, idle and any(p for _, _, p in self.strokes)),
                      (self.undo_btn, idle and bool(self.strokes or self.history)),
                      (self.clear_btn, idle and bool(self.strokes)),
                      (self.save_btn, idle and bool(self.history))):
            b.state(["!disabled"] if on else ["disabled"])

    # ------------------------------------------------------------------ painting
    def radius(self) -> float:
        return self.brush.get() * max(self.image.size)

    def _to_img(self, e) -> tuple[float, float]:
        k, ox, oy = self.view
        return (e.x - ox) / k, (e.y - oy) / k

    def _start(self, e, paint: bool):
        if self.busy or not self.view:
            return
        self.cur = ([self._to_img(e)], self.radius(), paint)
        self.strokes.append(self.cur)
        self._schedule()

    def _move(self, e):
        if self.cur is None:
            return
        self.cur[0].append(self._to_img(e))
        self._hover(e)
        self._schedule()

    def _end(self, _e):
        self.cur = None
        self._update_buttons()

    def _hover(self, e):
        self.cv.delete("cursor")
        if not self.view:
            return
        r = self.radius() * self.view[0]
        self.cv.create_oval(e.x - r, e.y - r, e.x + r, e.y + r, outline=self.c["gold"], width=1, tags="cursor")
        self._last_xy = (e.x, e.y)

    def _cursor_redraw(self):
        xy = getattr(self, "_last_xy", None)
        if xy:
            self._hover(type("E", (), {"x": xy[0], "y": xy[1]}))

    def _resize_brush(self, f: float):
        self.brush.set(min(0.12, max(0.005, self.brush.get() * f)))
        self._cursor_redraw()

    def mask(self, size: tuple[int, int] | None = None) -> Image.Image:
        """The painted strokes as a mask (white = erase) at `size` (default: the photo's size)."""
        w, h = self.image.size
        size = size or (w, h)
        k = size[0] / w
        m = Image.new("L", size, 0)
        d = ImageDraw.Draw(m)
        for pts, r, paint in self.strokes:
            fill = 255 if paint else 0
            rr = r * k
            p = [(x * k, y * k) for x, y in pts]
            if len(p) > 1:
                d.line(p, fill=fill, width=max(1, round(2 * rr)), joint="curve")
            for x, y in (p[0], p[-1]) if len(p) > 1 else p:
                d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=fill)
            for x, y in p[1:-1:max(1, len(p) // 64)] if len(p) > 2 else ():   # round the corners of sharp turns
                d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=fill)
        return m

    def undo(self):
        if self.busy:
            return
        if self.strokes:
            self.strokes.pop()
        elif self.history:
            self.image = self.history.pop()
        self.redraw()
        self._update_buttons()

    def clear(self):
        self.strokes.clear()
        self.redraw()
        self._update_buttons()

    # ------------------------------------------------------------------ drawing
    def _schedule(self):
        if self._pending is None:
            self._pending = self.after(25, self.redraw)

    def redraw(self):
        self._pending = None
        cw, ch = self.cv.winfo_width(), self.cv.winfo_height()
        if cw < 10 or ch < 10:
            return
        w, h = self.image.size
        k = min(cw / w, ch / h)
        dw, dh = max(1, round(w * k)), max(1, round(h * k))
        ox, oy = (cw - dw) // 2, (ch - dh) // 2
        self.view = (k, ox, oy)
        shown = self.image.resize((dw, dh), Image.BILINEAR)
        if self.strokes:
            m = self.mask((dw, dh)).point(lambda v: v * 150 // 255)
            shown = Image.composite(Image.new("RGB", (dw, dh), TINT), shown, m)
        self._photo = tk.PhotoImage(data=f"P6 {dw} {dh} 255 ".encode() + shown.tobytes(), format="PPM")   # not ImageTk (see gui.to_photo)
        self.cv.delete("img")
        self.cv.create_image(ox, oy, anchor="nw", image=self._photo, tags="img")
        self.cv.tag_lower("img")

    # ------------------------------------------------------------------ work
    def erase(self):
        if self.busy or not any(p for _, _, p in self.strokes):
            return
        mask, image = self.mask(), self.image
        self.busy = True
        self._update_buttons()
        self.status.configure(text="Erasing…", foreground=self.c["gold"])
        q = self.app.q

        def work():
            import tempfile
            try:
                q.put(("stage", ("Loading AI libraries", None, None, "ONNX Runtime")))
                import edit_photo
                edit_photo.set_progress_callback(lambda *a: q.put(("stage", a)))
                edit_photo.clear_cancel()
                with tempfile.TemporaryDirectory() as tmp:
                    src = Path(tmp) / "in.png"
                    image.save(src)
                    t = time.time()
                    out = edit_photo.process_image(src, Path(tmp) / "out.png", mode="erase", erase_mask=mask)
                    with Image.open(out) as im:
                        res = im.convert("RGB").copy()
                done.put((res, time.time() - t, None))
            except Exception:
                done.put((None, 0, traceback.format_exc()))

        def wait():   # Tk is not thread-safe: the result comes back through a queue
            try:
                self._done(*done.get_nowait())
            except queue.Empty:
                self.after(100, wait)

        done = queue.Queue()
        threading.Thread(target=work, daemon=True).start()
        self.after(100, wait)

    def _done(self, res: Image.Image | None, secs: float, err: str | None):
        self.busy = False
        if res is None:
            print(err)
            self.status.configure(text="Erasing failed: " + err.strip().splitlines()[-1][:160], foreground=self.c["err"])
        else:
            import eraser
            self.history.append(self.image)
            self.image = res
            self.strokes.clear()
            self.saved = None
            self.status.configure(text=f"Erased in {secs:.1f} s on {eraser.device() or 'CPU'} · paint more, or Save",
                                  foreground=self.c["ok"])
        self.redraw()
        self._update_buttons()

    def save(self):
        if self.busy or not self.history:
            return
        out = self.out_path
        out.parent.mkdir(parents=True, exist_ok=True)
        img = self.image
        if self.alpha is not None and self.alpha.getextrema()[0] < 250:   # transparent input stays transparent
            img = img.convert("RGBA")
            img.putalpha(self.alpha)
            out = out.with_suffix(".png")
        img.save(out, **({"quality": 95} if out.suffix.lower() in (".jpg", ".jpeg") else {}))
        self.saved = str(out)
        print(f"[DONE] Saved (no EXIF): {out}")
        self.app.q.put(("result", str(out)))
        self.status.configure(text=f"Saved {out.name}", foreground=self.c["ok"])

    def close(self):
        if self.busy:
            return
        if self.history and self.saved is None:
            from tkinter import messagebox
            a = messagebox.askyesnocancel("Eraser", "Save the erased photo before closing?", parent=self)
            if a is None:
                return
            if a:
                self.save()
        self.destroy()
