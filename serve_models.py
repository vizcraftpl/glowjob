"""Serves a models folder over HTTP with Range support, for testing the app's model download.

  python serve_models.py dist/GlowJob/models [--port 8765] [--drop-after-mb N]
  adb reverse tcp:8765 tcp:8765
  adb shell "echo http://127.0.0.1:8765/manifest.json > /sdcard/Android/data/pl.vizcraft.glowjob/files/models_url.txt"

--drop-after-mb cuts every response after N MB (tests that the app resumes).
"""
import argparse
import os
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial

DROP = 0


class RangeHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        start, end = 0, size - 1
        m = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        f = open(path, "rb")
        if m:
            start = int(m.group(1))
            end = int(m.group(2)) if m.group(2) else size - 1
            if start >= size:
                f.close()
                self.send_error(416)
                return None
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        f.seek(start)
        self._left = end - start + 1
        return f

    def copyfile(self, src, dst):
        sent = 0
        while self._left > 0:
            buf = src.read(min(1 << 20, self._left))
            if not buf:
                break
            dst.write(buf)
            self._left -= len(buf)
            sent += len(buf)
            if DROP and sent >= DROP << 20:
                self.log_message("dropping connection after %d MB (test)", sent >> 20)
                self.close_connection = True
                return


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder")
    a.add_argument("--port", type=int, default=8765)
    a.add_argument("--drop-after-mb", type=int, default=0)
    args = a.parse_args()
    DROP = args.drop_after_mb
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), partial(RangeHandler, directory=args.folder))
    print(f"serving {args.folder} on http://127.0.0.1:{args.port}/manifest.json", flush=True)
    srv.serve_forever()
