# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Mock HTTP server for the remote-parity harness.

Serves checked-in .tgm fixtures with Range + HEAD support and records
each incoming request as a raw `RequestRecord` (method, path, range
header, status, response bytes). The orchestrator later normalises and
classifies those raw entries into the `ScanEvent` schema in
`schema.json`.

URL shape: ``http://127.0.0.1:<port>/<run_id>/<fixture>.tgm``.
The first path segment is the opaque run identifier used to segregate
request logs per driver invocation. The remaining segments name a file
under the configured fixture directory.

Control endpoints (underscore-prefixed so they can't collide with a
``run_id``, which must start with ``[A-Za-z0-9]``):

- ``POST /_reset`` — clears all in-memory logs.
- ``GET /_log/<run_id>`` — returns that run's log as newline-delimited JSON.

Pass ``--no-log-requests`` to disable the per-request log entirely.
The Vitest wall-clock bench uses this so that long bench cycles can't
accumulate an unbounded per-``run_id`` log; ``run_parity.py`` and the
NDJSON metrics runner leave logging enabled because they consume the
log to extract request counters.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import NamedTuple
from urllib.parse import urlsplit

_RUN_ID_RE = re.compile(r"^/(?P<run_id>[A-Za-z0-9][A-Za-z0-9_-]*)/(?P<rest>.+)$")
_CONTROL_LOG_RE = re.compile(r"^/_log/(?P<run_id>[A-Za-z0-9][A-Za-z0-9_-]*)/?$")


class RequestRecord(NamedTuple):
    """One observed HTTP request.

    Category / direction / scan_round / logical_range fields from
    `schema.json` are NOT set here — the orchestrator fills them in
    after observing the log, because only the orchestrator knows which
    request belongs to which scan round for each language's protocol.
    """

    method: str
    path: str
    range_header: str | None
    status: int
    response_bytes: int


class _Answer(NamedTuple):
    status: int
    headers: tuple[tuple[str, str], ...]
    body: bytes = b""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        pass

    @property
    def server_state(self) -> _ServerState:
        return self.server.state  # type: ignore[attr-defined]

    def do_POST(self) -> None:
        if urlsplit(self.path).path == "/_reset":
            self.server_state.reset()
            self._send_empty(204)
            return
        self._send_empty(404)

    def do_HEAD(self) -> None:
        self._serve(method="HEAD")

    def do_GET(self) -> None:
        parsed_path = urlsplit(self.path).path
        log_match = _CONTROL_LOG_RE.match(parsed_path)
        if log_match:
            self._send_log(log_match.group("run_id"))
            return
        self._serve(method="GET")

    def _serve(self, *, method: str) -> None:
        arrival = self.server_state.next_arrival()
        parsed_path = urlsplit(self.path).path
        range_header = self.headers.get("Range")
        match = _RUN_ID_RE.match(parsed_path)
        answer = self._answer(method, match, range_header)

        # Log before the first byte goes out. A client sends its next request
        # as soon as it has an answer, on a new connection and so on another
        # thread: an entry written after the answer can come after that next
        # request's entry. It also keeps the evidence of a request whose client
        # closes the connection before the answer is written.
        self.server_state.append(
            match.group("run_id") if match else None,
            arrival,
            RequestRecord(
                method=method,
                path=parsed_path,
                range_header=range_header,
                status=answer.status,
                response_bytes=len(answer.body),
            ),
        )

        self.send_response(answer.status)
        for name, value in answer.headers:
            self.send_header(name, value)
        self.end_headers()
        if answer.body:
            self.wfile.write(answer.body)

    def _answer(
        self, method: str, match: re.Match[str] | None, range_header: str | None
    ) -> _Answer:
        """Decide the whole answer to a HEAD or GET without sending any of it."""
        not_found = _Answer(404, (("Content-Length", "0"),))
        if not match:
            return not_found

        fixture_path = self.server_state.fixtures_dir / match.group("rest")
        if not self._fixture_is_safe(fixture_path):
            return not_found

        try:
            data = fixture_path.read_bytes()
        except OSError:
            # FileNotFoundError, IsADirectoryError, PermissionError,
            # ENAMETOOLONG, ELOOP — anything that prevents reading
            # the fixture is a clean 404 from the harness's point
            # of view.
            return not_found

        total = len(data)
        whole_file = (("Content-Length", str(total)), ("Accept-Ranges", "bytes"))

        if method == "HEAD":
            return _Answer(200, whole_file)

        if range_header is None:
            return _Answer(200, whole_file, data)

        parsed_range = self._parse_range(range_header, total)
        if parsed_range is None:
            return _Answer(
                416, (("Content-Range", f"bytes */{total}"), ("Content-Length", "0"))
            )

        start, end_exclusive = parsed_range
        chunk = data[start:end_exclusive]
        return _Answer(
            206,
            (
                ("Content-Range", f"bytes {start}-{end_exclusive - 1}/{total}"),
                ("Content-Length", str(len(chunk))),
            ),
            chunk,
        )

    def _send_log(self, run_id: str) -> None:
        records = self.server_state.snapshot(run_id)
        body = "\n".join(json.dumps(r._asdict()) for r in records)
        encoded = body.encode("utf-8") + b"\n"
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_empty(self, status: int) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _fixture_is_safe(self, candidate: pathlib.Path) -> bool:
        """Reject path traversal by requiring `candidate` to resolve under fixtures_dir."""
        try:
            resolved = candidate.resolve()
            base = self.server_state.fixtures_dir.resolve()
            resolved.relative_to(base)
        except (ValueError, OSError):
            return False
        return True

    @staticmethod
    def _parse_range(header: str, total: int) -> tuple[int, int] | None:
        """Parse ``bytes=a-b`` or ``bytes=-n`` into ``[start, end_exclusive)``.

        Returns ``None`` for an unsatisfiable or malformed range.
        """
        if not header.startswith("bytes="):
            return None
        spec = header[len("bytes=") :].strip()
        if spec.startswith("-"):
            try:
                suffix_len = int(spec[1:])
            except ValueError:
                return None
            if suffix_len <= 0:
                return None
            return max(0, total - suffix_len), total

        if "-" not in spec:
            return None
        start_s, end_s = spec.split("-", 1)
        try:
            start = int(start_s)
        except ValueError:
            return None
        if start < 0 or start >= total:
            return None
        if not end_s:
            return start, total
        try:
            end_inclusive = int(end_s)
        except ValueError:
            return None
        if end_inclusive < start:
            return None
        return start, min(end_inclusive + 1, total)


class _ServerState:
    def __init__(
        self, fixtures_dir: pathlib.Path, *, log_requests: bool = True
    ) -> None:
        self.fixtures_dir = fixtures_dir
        self._log_requests = log_requests
        self._lock = threading.Lock()
        self._arrivals = itertools.count()
        self._log: dict[str, list[tuple[int, RequestRecord]]] = {}

    def next_arrival(self) -> int:
        """Number a request as it arrives; the log is listed in this order."""
        with self._lock:
            return next(self._arrivals)

    def append(self, run_id: str | None, arrival: int, record: RequestRecord) -> None:
        if not self._log_requests:
            return
        key = run_id or "__untagged__"
        with self._lock:
            self._log.setdefault(key, []).append((arrival, record))

    def snapshot(self, run_id: str) -> list[RequestRecord]:
        with self._lock:
            entries = sorted(self._log.get(run_id, []), key=lambda entry: entry[0])
        return [record for _arrival, record in entries]

    def reset(self) -> None:
        with self._lock:
            self._log.clear()


class MockServer:
    def __init__(
        self,
        fixtures_dir: pathlib.Path,
        port: int = 0,
        *,
        log_requests: bool = True,
    ) -> None:
        self._fixtures_dir = fixtures_dir
        self._requested_port = port
        self._log_requests = log_requests
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._httpd is None:
            raise RuntimeError("MockServer not started")
        return self._httpd.server_address[1]

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def url_for(self, run_id: str, fixture_name: str) -> str:
        return f"{self.base_url}/{run_id}/{fixture_name}"

    def log_for(self, run_id: str) -> list[RequestRecord]:
        if self._httpd is None:
            raise RuntimeError("MockServer not started")
        return self._httpd.state.snapshot(run_id)  # type: ignore[attr-defined]

    def start(self) -> None:
        if self._httpd is not None:
            raise RuntimeError("MockServer already started")
        httpd = ThreadingHTTPServer(("127.0.0.1", self._requested_port), _Handler)
        httpd.state = _ServerState(  # type: ignore[attr-defined]
            self._fixtures_dir, log_requests=self._log_requests
        )
        self._httpd = httpd
        self._thread = threading.Thread(
            target=httpd.serve_forever, name="parity-mock-server", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                raise RuntimeError("MockServer thread failed to exit within 5s")
        self._httpd = None
        self._thread = None

    def __enter__(self) -> MockServer:
        self.start()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, add_help=True)
    parser.add_argument(
        "--fixtures-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).parent / "fixtures",
        help="Directory containing .tgm fixtures",
    )
    parser.add_argument("--port", type=int, default=0, help="Port (0 = auto)")
    parser.add_argument(
        "--no-log-requests",
        action="store_true",
        help="Disable per-request logging.  Use for long bench cycles that "
        "don't query the log so the per-run_id buffer can't grow unbounded.",
    )
    args = parser.parse_args(argv)

    if not args.fixtures_dir.exists():
        print(
            f"error: fixtures dir {args.fixtures_dir} does not exist. "
            "Run tools/gen_fixtures.py first.",
            file=sys.stderr,
        )
        return 2

    server = MockServer(
        args.fixtures_dir, args.port, log_requests=not args.no_log_requests
    )
    server.start()
    try:
        print(f"serving {args.fixtures_dir} on {server.base_url}")
        print("press Ctrl-C to stop")
        threading.Event().wait()
    except KeyboardInterrupt:
        # Ctrl-C is the documented way to stop this stand-alone server;
        # swallow the interrupt so the user gets a clean exit. Cleanup
        # happens in the `finally` block below.
        pass
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
