#!/usr/bin/env python3
"""Local cross-platform web server for reviewing detected beat grids.

Serves static files from the `web/` directory and exposes:
  GET  /api/marks         -> returns {"marks": {...}, "file": "web/marks.json"}
  POST /api/marks         -> atomically merges incoming mark(s) into web/marks.json
  GET  /audio/<filename>  -> serves from web/audio/<filename>, or falls back to the
                             exact `source` path recorded in grids.json

Usage:
  python3 web/server.py [--host 127.0.0.1] [--port 8765] [--open]
"""
from __future__ import annotations

import argparse
import functools
import json
import mimetypes
import os
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent
DEFAULT_GRIDS_FILE = ROOT / "grids.json"
DEFAULT_MARKS_FILE = ROOT / "marks.json"
MAX_BODY_BYTES = 16 * 1024 * 1024
STREAM_CHUNK_BYTES = 256 * 1024
_LOCK = threading.Lock()
_MARKS_CACHE: dict[Path, tuple[tuple[int, int] | None, dict[str, dict]]] = {}


def _has_mark_data(mark: object) -> bool:
    if not isinstance(mark, dict):
        return False
    return bool(
        mark.get("shiftMs")
        or mark.get("beatShift")
        or mark.get("kick") is not None
        or mark.get("bpm")
        or mark.get("grid")
        or mark.get("truth")
        or mark.get("overrideSteady")
        or mark.get("overrideBpm") is not None
        or (isinstance(mark.get("flips"), list) and len(mark["flips"]) > 0)
        or (isinstance(mark.get("notes"), str) and mark["notes"].strip())
    )


def _should_keep(mark: object) -> bool:
    return isinstance(mark, dict) and (_has_mark_data(mark) or mark.get("updatedAt") is not None)


def _marks_stat(marks_file: Path) -> tuple[int, int] | None:
    try:
        st = marks_file.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _load_marks_locked(marks_file: Path) -> dict[str, dict]:
    sig = _marks_stat(marks_file)
    cached = _MARKS_CACHE.get(marks_file)
    if cached is not None and cached[0] == sig:
        return cached[1]
    if sig is None:
        _MARKS_CACHE[marks_file] = (None, {})
        return {}
    try:
        data = json.loads(marks_file.read_text(encoding="utf-8"))
    except Exception:
        return {}
    parsed: dict[str, dict] = {}
    if isinstance(data, dict):
        if "marks" in data and isinstance(data["marks"], dict) and len(data) <= 3:
            parsed = {k: v for k, v in data["marks"].items() if isinstance(k, str) and isinstance(v, dict)}
        else:
            parsed = {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, dict)}
    _MARKS_CACHE[marks_file] = (sig, parsed)
    return parsed


def _save_marks_locked(marks_file: Path, marks: dict[str, dict]) -> None:
    tmp = marks_file.with_suffix(".json.tmp")
    payload = json.dumps(marks, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    for attempt in range(5):
        try:
            os.replace(tmp, marks_file)
            _MARKS_CACHE[marks_file] = (_marks_stat(marks_file), marks)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05)


def _merge_entry(existing: dict | None, incoming: dict) -> dict:
    if existing is None:
        return incoming
    ex_ts = existing.get("updatedAt")
    in_ts = incoming.get("updatedAt")
    if isinstance(ex_ts, (int, float)) and isinstance(in_ts, (int, float)):
        return incoming if in_ts >= ex_ts else existing
    if isinstance(in_ts, (int, float)):
        return incoming
    if isinstance(ex_ts, (int, float)):
        return existing
    if _has_mark_data(incoming):
        return incoming
    return existing


class AudioSourceIndex:
    """Maps track filenames in grids.json to their original `source` paths on disk."""

    def __init__(self, grids_file: Path) -> None:
        self._grids_file = grids_file
        self._mtime: float | None = None
        self._map: dict[str, Path] = {}
        self._lock = threading.Lock()

    def lookup(self, filename: str) -> Path | None:
        with self._lock:
            self._refresh_locked()
            return self._map.get(filename)

    def _refresh_locked(self) -> None:
        try:
            mtime = self._grids_file.stat().st_mtime
        except OSError:
            self._mtime = None
            self._map = {}
            return
        if mtime == self._mtime:
            return
        try:
            data = json.loads(self._grids_file.read_text(encoding="utf-8"))
        except Exception:
            return
        mapping: dict[str, Path] = {}
        for track in data.get("tracks", []):
            if isinstance(track, dict):
                fname = track.get("file")
                src = track.get("source")
                if isinstance(fname, str) and isinstance(src, str) and src:
                    mapping[fname] = Path(src)
        self._mtime = mtime
        self._map = mapping


class BeatCheckHandler(SimpleHTTPRequestHandler):
    def __init__(
        self,
        *args: object,
        grids_file: Path,
        marks_file: Path,
        audio_index: AudioSourceIndex,
        **kwargs: object,
    ) -> None:
        self.grids_file = grids_file
        self.marks_file = marks_file
        self.audio_index = audio_index
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]

    def end_headers(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html", "/grids.json") or path.startswith("/api/"):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _send_json(self, status: int, body: dict) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _serve_file(self, path: Path, cacheable: bool = False) -> None:
        try:
            st = path.stat()
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        ctype, _ = mimetypes.guess_type(str(path))
        size = st.st_size
        range_hdr = self.headers.get("Range")
        start, end = 0, size - 1
        status = HTTPStatus.OK
        if range_hdr and range_hdr.startswith("bytes=") and size > 0:
            spec = range_hdr[len("bytes=") :].split(",", 1)[0].strip()
            parts = spec.split("-", 1)
            if len(parts) == 2:
                try:
                    if parts[0] == "":
                        suffix = int(parts[1])
                        start = max(0, size - suffix)
                    else:
                        start = int(parts[0])
                        end = int(parts[1]) if parts[1] else size - 1
                    if 0 <= start <= end < size:
                        status = HTTPStatus.PARTIAL_CONTENT
                    else:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return
                except ValueError:
                    start, end = 0, size - 1
        length = (end - start + 1) if size > 0 else 0
        self.send_response(status)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if cacheable:
            self.send_header("Cache-Control", "private, max-age=3600")
        self.end_headers()
        if length <= 0:
            return
        with open(path, "rb") as fh:
            if start:
                fh.seek(start)
            remaining = length
            while remaining > 0:
                chunk = fh.read(min(STREAM_CHUNK_BYTES, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_GET(self) -> None:
        req_path = urlparse(self.path).path
        if req_path == "/api/marks":
            with _LOCK:
                marks = dict(_load_marks_locked(self.marks_file))
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "marks": marks, "count": len(marks), "file": str(self.marks_file.name)},
            )
            return

        if req_path == "/grids.json" and self.grids_file != ROOT / "grids.json":
            self._serve_file(self.grids_file)
            return

        if req_path.startswith("/audio/"):
            name = unquote(req_path[len("/audio/") :])
            # Only allow single-segment filenames (no directory traversal).
            if name and "/" not in name and "\\" not in name and name not in (".", ".."):
                local_copy = ROOT / "audio" / name
                if local_copy.is_file():
                    self._serve_file(local_copy, cacheable=True)
                    return
                mapped = self.audio_index.lookup(name)
                if mapped is not None and mapped.is_file():
                    self._serve_file(mapped, cacheable=True)
                    return
            self.send_error(HTTPStatus.NOT_FOUND, "Audio file not found")
            return

        super().do_GET()

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/marks":
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid Content-Length"})
            return
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid body size"})
            return

        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid JSON: {exc}"})
            return

        updates: dict[str, dict] = {}
        if isinstance(payload, dict) and isinstance(payload.get("file"), str) and isinstance(payload.get("mark"), dict):
            updates[payload["file"]] = payload["mark"]
        elif isinstance(payload, dict) and isinstance(payload.get("marks"), dict):
            for key, val in payload["marks"].items():
                if isinstance(key, str) and isinstance(val, dict):
                    updates[key] = val
        elif isinstance(payload, dict):
            for key, val in payload.items():
                if isinstance(key, str) and isinstance(val, dict):
                    updates[key] = val
        else:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Expected JSON object"})
            return

        with _LOCK:
            marks = _load_marks_locked(self.marks_file)
            changed = False
            for fname, incoming in updates.items():
                if not _should_keep(incoming) and fname not in marks:
                    continue
                merged = _merge_entry(marks.get(fname), incoming)
                if marks.get(fname) != merged:
                    marks[fname] = merged
                    changed = True
            if changed or not self.marks_file.is_file():
                _save_marks_locked(self.marks_file, marks)
            count = len(marks)

        self._send_json(
            HTTPStatus.OK,
            {"ok": True, "count": count, "file": str(self.marks_file.name)},
        )

    def log_message(self, format: str, *args: object) -> None:
        sys.stderr.write(f"[web] {self.address_string()} - {format % args}\n")
        sys.stderr.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the beat-detect web review UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")
    parser.add_argument("--grids", type=Path, default=DEFAULT_GRIDS_FILE, help="Path to grids.json")
    parser.add_argument("--marks", type=Path, default=DEFAULT_MARKS_FILE, help="Path to marks.json")
    parser.add_argument("--open", action="store_true", help="Open the UI in your default browser")
    args = parser.parse_args()

    grids_file = args.grids.resolve()
    marks_file = args.marks.resolve()
    audio_index = AudioSourceIndex(grids_file)

    handler = functools.partial(
        BeatCheckHandler,
        directory=str(ROOT),
        grids_file=grids_file,
        marks_file=marks_file,
        audio_index=audio_index,
    )
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Serving {ROOT} at {url} (grids: {grids_file}, marks: {marks_file})", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
