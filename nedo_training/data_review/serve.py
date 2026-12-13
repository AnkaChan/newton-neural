"""Serve the review site on localhost, with byte-range support.

``python3 -m http.server`` ignores ``Range`` requests, so a browser cannot seek in the
videos. This server answers them. Standard library only.

    python3 serve.py            # http://127.0.0.1:8765/
"""

import argparse
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import re


class Handler(SimpleHTTPRequestHandler):
    def send_head(self):
        self.range = None
        header = self.headers.get("Range")
        path = self.translate_path(self.path)
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip()) if header else None
        if not match or not os.path.isfile(path) or not (match.group(1) or match.group(2)):
            return super().send_head()
        size = os.path.getsize(path)
        if match.group(1):
            first, last = int(match.group(1)), int(match.group(2)) if match.group(2) else size - 1
        else:                                             # the last N bytes
            first, last = max(0, size - int(match.group(2))), size - 1
        last = min(last, size - 1)
        if first > last:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return None
        handle = open(path, "rb")
        handle.seek(first)
        self.range = last - first + 1
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.send_header("Content-Length", str(self.range))
        self.send_header("Last-Modified", self.date_time_string(os.path.getmtime(path)))
        self.end_headers()
        return handle

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def copyfile(self, source, output):
        if self.range is None:
            return super().copyfile(source, output)
        left = self.range
        while left > 0:
            block = source.read(min(65536, left))
            if not block:
                break
            output.write(block)
            left -= len(block)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--bind", default="127.0.0.1")
    args = parser.parse_args()
    site = Path(__file__).resolve().parent / "site"
    server = ThreadingHTTPServer((args.bind, args.port), partial(Handler, directory=str(site)))
    print(f"serving {site} at http://{args.bind}:{args.port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
