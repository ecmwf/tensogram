# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Unit tests for the remote-parity harness internals.

These tests do not require the Rust driver binary or `npm install`
under `drivers/`, but the `TestMockServer` cases serve checked-in
fixtures from `fixtures/` and skip when those are missing.
Run `tools/gen_fixtures.py` (or `make remote-parity-fixtures`) to
populate them. Coverage:

- `classifier.classify` — status-aware categorisation, range parsing
- `classifier.RoundBuilder` — round assignment invariants
- `mock_server` — HEAD/Range/404/416/path-traversal behaviour
- `run_parity._check_no_duplicate_run_ids` — duplicate-run_id guard
- Schema contract — keys + enums match the ScanEvent schema
"""

from __future__ import annotations

import json
import pathlib
import select
import socket
import sys
import threading
import urllib.error
import urllib.request

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import mock_server
from classifier import (
    NON_SCAN_ROUND,
    PREAMBLE_BYTES,
    FixtureLayout,
    Observation,
    RoundBuilder,
    classify,
)
from mock_server import MockServer
from run_parity import DriverCase, _check_no_duplicate_run_ids

_THIS_DIR = pathlib.Path(__file__).resolve().parent
_FIXTURES_DIR = _THIS_DIR / "fixtures"
_SCHEMA_PATH = _THIS_DIR / "schema.json"
_HTTP_TIMEOUT = 5.0


class _Gate:
    """Hold the first call of ``owner.name`` until ``release`` is set."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, owner: type, name: str) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        original = getattr(owner, name)
        first_call = threading.Lock()

        def gated(*args: object) -> object:
            if first_call.acquire(blocking=False):
                self.entered.set()
                self.release.wait(_HTTP_TIMEOUT)
            return original(*args)

        monkeypatch.setattr(owner, name, gated)


def _send_request(
    server: MockServer,
    method: str,
    run_id: str,
    range_header: str | None,
    fixture: str = "single-msg.tgm",
) -> socket.socket:
    """Send one request on its own connection, without waiting for the answer."""
    lines = [f"{method} /{run_id}/{fixture} HTTP/1.0"]
    if range_header is not None:
        lines.append(f"Range: {range_header}")
    sock = socket.create_connection(("127.0.0.1", server.port), timeout=_HTTP_TIMEOUT)
    sock.sendall("\r\n".join([*lines, "", ""]).encode("ascii"))
    return sock


def _answer_waiting(sock: socket.socket) -> bool:
    """True once any byte of the answer has reached the client.

    Over loopback a sent byte is there at once; the wait only runs out when the
    server has sent nothing.
    """
    readable, _, _ = select.select([sock], [], [], 0.5)
    return bool(readable)


def _read_to_close(sock: socket.socket) -> bytes:
    """Read until the server closes the connection, which ends its handler.

    A socket that was already read to the end and closed returns ``b""``.
    """
    if sock.fileno() == -1:
        return b""
    with sock:
        return b"".join(iter(lambda: sock.recv(65536), b""))


class TestClassify:
    def test_head_is_probe(self) -> None:
        r = classify(Observation("HEAD", None, 200, 0))
        assert r.category == "probe"
        assert r.direction == "none"
        assert r.logical_range == (0, 0)

    def test_get_200_is_fallback(self) -> None:
        r = classify(Observation("GET", None, 200, 1000))
        assert r.category == "fallback"
        assert r.direction == "none"
        assert r.logical_range == (0, 1000)

    def test_get_206_preamble_is_scan_forward(self) -> None:
        r = classify(Observation("GET", "bytes=0-23", 206, PREAMBLE_BYTES))
        assert r.category == "scan"
        assert r.direction == "forward"
        assert r.logical_range == (0, PREAMBLE_BYTES)

    def test_get_206_non_preamble_size_is_payload(self) -> None:
        for length in (8, 16, 32, 256, 10000):
            r = classify(Observation("GET", f"bytes=0-{length - 1}", 206, length))
            assert r.category == "payload", f"length={length}"
            assert r.direction == "none", f"length={length}"

    @pytest.mark.parametrize("status", [404, 416, 500, 503])
    def test_non_success_status_is_error(self, status: int) -> None:
        r = classify(Observation("GET", "bytes=0-23", status, 0))
        assert r.category == "error"
        assert r.direction == "none"

    def test_unknown_method_is_error(self) -> None:
        r = classify(Observation("PATCH", None, 200, 0))
        assert r.category == "error"

    def test_missing_range_uses_response_bytes(self) -> None:
        r = classify(Observation("GET", None, 200, 512))
        assert r.logical_range == (0, 512)

    def test_open_ended_range_uses_response_bytes(self) -> None:
        r = classify(Observation("GET", "bytes=10-", 206, 100))
        assert r.logical_range == (10, 110)

    def test_malformed_range_falls_back(self) -> None:
        r = classify(Observation("GET", "bytes=not-valid", 206, PREAMBLE_BYTES))
        assert r.logical_range == (0, PREAMBLE_BYTES)

    def test_malformed_end_clamps_to_served_bytes(self) -> None:
        r = classify(Observation("GET", "bytes=10-abc", 206, PREAMBLE_BYTES))
        assert r.logical_range == (10, 10 + PREAMBLE_BYTES)

    def test_inverted_range_clamps_to_served_bytes(self) -> None:
        r = classify(Observation("GET", "bytes=10-5", 206, PREAMBLE_BYTES))
        assert r.logical_range == (10, 10 + PREAMBLE_BYTES)

    def test_negative_start_falls_back(self) -> None:
        r = classify(Observation("GET", "bytes=--5-10", 206, PREAMBLE_BYTES))
        assert r.logical_range == (0, PREAMBLE_BYTES)

    def test_explicit_range_is_clamped_to_served(self) -> None:
        r = classify(Observation("GET", "bytes=0-9999", 206, PREAMBLE_BYTES))
        assert r.logical_range == (0, PREAMBLE_BYTES)


class TestRoundBuilder:
    def test_each_scan_gets_new_round(self) -> None:
        builder = RoundBuilder()
        a = classify(Observation("GET", "bytes=0-23", 206, PREAMBLE_BYTES))
        b = classify(Observation("GET", "bytes=100-123", 206, PREAMBLE_BYTES))
        round_a, _ = builder.assign(a)
        round_b, _ = builder.assign(b)
        assert round_a == 0
        assert round_b == 1

    def test_non_scan_events_get_non_scan_round(self) -> None:
        builder = RoundBuilder()
        probe = classify(Observation("HEAD", None, 200, 0))
        round_id, _ = builder.assign(probe)
        assert round_id == NON_SCAN_ROUND

    def test_round_counter_ignores_non_scan(self) -> None:
        builder = RoundBuilder()
        scan0 = classify(Observation("GET", "bytes=0-23", 206, PREAMBLE_BYTES))
        probe = classify(Observation("HEAD", None, 200, 0))
        scan1 = classify(Observation("GET", "bytes=100-123", 206, PREAMBLE_BYTES))
        r0, _ = builder.assign(scan0)
        rp, _ = builder.assign(probe)
        r1, _ = builder.assign(scan1)
        assert r0 == 0
        assert rp == NON_SCAN_ROUND
        assert r1 == 1


class TestRoundBuilderBidirectional:
    """Bidirectional state machine: a round contains distinct roles;
    a role-collision opens a new round.  Either of the paired
    fwd/bwd requests can arrive first on the wire.
    """

    @staticmethod
    def _layout(starts: tuple[int, ...], length: int) -> FixtureLayout:
        return FixtureLayout(
            message_starts=frozenset(starts),
            message_ends=frozenset(s + length for s in starts),
            total_size=max(starts) + length if starts else 0,
        )

    def test_paired_fwd_then_bwd_share_round(self) -> None:
        layout = self._layout((0, 100), 100)
        builder = RoundBuilder(forward_only=False)
        fwd = classify(Observation("GET", "bytes=0-23", 206, PREAMBLE_BYTES), layout)
        bwd_pa = classify(
            Observation("GET", "bytes=176-199", 206, PREAMBLE_BYTES), layout
        )
        round_a, role_a = builder.assign(fwd)
        round_b, role_b = builder.assign(bwd_pa)
        assert (round_a, role_a) == (0, "fwd_preamble")
        assert (round_b, role_b) == (0, "bwd_postamble")

    def test_reordered_paired_bwd_then_fwd_share_round(self) -> None:
        layout = self._layout((0, 100), 100)
        builder = RoundBuilder(forward_only=False)
        bwd_pa = classify(
            Observation("GET", "bytes=176-199", 206, PREAMBLE_BYTES), layout
        )
        fwd = classify(Observation("GET", "bytes=0-23", 206, PREAMBLE_BYTES), layout)
        round_b, role_b = builder.assign(bwd_pa)
        round_f, role_f = builder.assign(fwd)
        assert (round_b, role_b) == (0, "bwd_postamble")
        assert (round_f, role_f) == (0, "fwd_preamble")

    def test_role_collision_opens_new_round(self) -> None:
        layout = self._layout((0, 100, 200), 100)
        builder = RoundBuilder(forward_only=False)
        a = classify(Observation("GET", "bytes=0-23", 206, PREAMBLE_BYTES), layout)
        b = classify(Observation("GET", "bytes=100-123", 206, PREAMBLE_BYTES), layout)
        c = classify(Observation("GET", "bytes=200-223", 206, PREAMBLE_BYTES), layout)
        ra, role_a = builder.assign(a)
        rb, role_b = builder.assign(b)
        rc, role_c = builder.assign(c)
        assert (ra, role_a) == (0, "fwd_preamble")
        assert (rb, role_b) == (1, "fwd_preamble")
        assert (rc, role_c) == (2, "fwd_preamble")

    def test_paired_then_new_paired_round(self) -> None:
        layout = self._layout((0, 100, 200, 300), 100)
        builder = RoundBuilder(forward_only=False)
        fwd0 = classify(Observation("GET", "bytes=0-23", 206, PREAMBLE_BYTES), layout)
        bwd0 = classify(
            Observation("GET", "bytes=376-399", 206, PREAMBLE_BYTES), layout
        )
        fwd1 = classify(
            Observation("GET", "bytes=100-123", 206, PREAMBLE_BYTES), layout
        )
        bwd1 = classify(
            Observation("GET", "bytes=276-299", 206, PREAMBLE_BYTES), layout
        )
        r0a, role_0a = builder.assign(fwd0)
        r0b, role_0b = builder.assign(bwd0)
        r1a, role_1a = builder.assign(fwd1)
        r1b, role_1b = builder.assign(bwd1)
        assert (r0a, role_0a) == (0, "fwd_preamble")
        assert (r0b, role_0b) == (0, "bwd_postamble")
        assert (r1a, role_1a) == (1, "fwd_preamble")
        assert (r1b, role_1b) == (1, "bwd_postamble")


class TestMockServer:
    @pytest.fixture(autouse=True)
    def _fixtures_ready(self) -> None:
        if not _FIXTURES_DIR.exists() or not any(_FIXTURES_DIR.glob("*.tgm")):
            pytest.skip("fixtures/ missing; run tools/gen_fixtures.py")

    def test_head_returns_accept_ranges(self) -> None:
        with MockServer(_FIXTURES_DIR) as server:
            url = server.url_for("unit-test-head", "single-msg.tgm")
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
                assert resp.status == 200
                assert resp.headers["Accept-Ranges"] == "bytes"
                assert int(resp.headers["Content-Length"]) > 0

    def test_range_request_returns_206(self) -> None:
        with MockServer(_FIXTURES_DIR) as server:
            url = server.url_for("unit-test-range", "single-msg.tgm")
            req = urllib.request.Request(url, headers={"Range": "bytes=0-23"})
            with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
                assert resp.status == 206
                body = resp.read()
                assert len(body) == 24

    def test_suffix_range_supported(self) -> None:
        with MockServer(_FIXTURES_DIR) as server:
            url = server.url_for("unit-test-suffix", "single-msg.tgm")
            req = urllib.request.Request(url, headers={"Range": "bytes=-8"})
            with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
                assert resp.status == 206
                body = resp.read()
                assert len(body) == 8

    def test_out_of_range_returns_416(self) -> None:
        with MockServer(_FIXTURES_DIR) as server:
            url = server.url_for("unit-test-416", "single-msg.tgm")
            req = urllib.request.Request(url, headers={"Range": "bytes=999999-9999999"})
            with pytest.raises(urllib.error.HTTPError) as excinfo:
                urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT)
            try:
                assert excinfo.value.code == 416
            finally:
                excinfo.value.close()

    def test_unknown_fixture_returns_404(self) -> None:
        with MockServer(_FIXTURES_DIR) as server:
            url = server.url_for("unit-test-404", "does-not-exist.tgm")
            with pytest.raises(urllib.error.HTTPError) as excinfo:
                urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT)
            try:
                assert excinfo.value.code == 404
            finally:
                excinfo.value.close()

    def test_path_traversal_rejected(self) -> None:
        with MockServer(_FIXTURES_DIR) as server:
            url = f"{server.base_url}/unit-test-traversal/../../../etc/passwd"
            with pytest.raises(urllib.error.HTTPError) as excinfo:
                urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT)
            try:
                assert excinfo.value.code == 404
            finally:
                excinfo.value.close()

    def test_directory_path_returns_404(self) -> None:
        # Requesting the fixtures directory itself (a directory, not a
        # file) used to bubble IsADirectoryError out of _serve; the
        # harness now responds with a clean 404 and logs the request.
        with MockServer(_FIXTURES_DIR) as server:
            (_FIXTURES_DIR / "subdir-for-test").mkdir(exist_ok=True)
            try:
                url = server.url_for("unit-test-isdir", "subdir-for-test")
                with pytest.raises(urllib.error.HTTPError) as excinfo:
                    urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT)
                try:
                    assert excinfo.value.code == 404
                finally:
                    excinfo.value.close()
            finally:
                (_FIXTURES_DIR / "subdir-for-test").rmdir()

    def test_log_endpoint_returns_per_run(self) -> None:
        with MockServer(_FIXTURES_DIR) as server:
            url = server.url_for("unit-test-log-a", "single-msg.tgm")
            req = urllib.request.Request(url, headers={"Range": "bytes=0-23"})
            with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
                resp.read()
            log_url = f"{server.base_url}/_log/unit-test-log-a"
            with urllib.request.urlopen(log_url, timeout=_HTTP_TIMEOUT) as log_resp:
                log_body = log_resp.read().decode("utf-8")
            entries = [
                json.loads(line) for line in log_body.splitlines() if line.strip()
            ]
            assert len(entries) == 1
            assert entries[0]["method"] == "GET"
            assert entries[0]["status"] == 206

    def test_reset_clears_log(self) -> None:
        with MockServer(_FIXTURES_DIR) as server:
            url = server.url_for("unit-test-reset", "single-msg.tgm")
            req = urllib.request.Request(url, headers={"Range": "bytes=0-23"})
            with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
                resp.read()

            reset = urllib.request.Request(f"{server.base_url}/_reset", method="POST")
            with urllib.request.urlopen(reset, timeout=_HTTP_TIMEOUT) as resp:
                assert resp.status == 204

            log_url = f"{server.base_url}/_log/unit-test-reset"
            with urllib.request.urlopen(log_url, timeout=_HTTP_TIMEOUT) as log_resp:
                log_body = log_resp.read().decode("utf-8")
            entries = [line for line in log_body.splitlines() if line.strip()]
            assert entries == []

    def test_sequential_requests_are_logged_in_order(self, monkeypatch) -> None:
        # Hold the first handler where it writes its log entry. A sequential
        # client sends its next request as soon as it has an answer, so if the
        # first handler has already answered, the second request goes out while
        # the first is still unlogged.
        gate = _Gate(monkeypatch, mock_server._ServerState, "append")
        with MockServer(_FIXTURES_DIR) as server:
            first = _send_request(server, "GET", "unit-test-order", "bytes=0-23")
            assert gate.entered.wait(_HTTP_TIMEOUT)
            if not _answer_waiting(first):
                gate.release.set()
                _read_to_close(first)
            second = _send_request(server, "GET", "unit-test-order", "bytes=24-47")
            _read_to_close(second)
            gate.release.set()
            _read_to_close(first)

            ranges = [r.range_header for r in server.log_for("unit-test-order")]
            assert ranges == ["bytes=0-23", "bytes=24-47"]

    @pytest.mark.parametrize(
        ("method", "fixture", "range_header", "status", "response_bytes"),
        [
            ("HEAD", "single-msg.tgm", None, 200, 0),
            ("GET", "single-msg.tgm", None, 200, None),
            ("GET", "single-msg.tgm", "bytes=0-23", 206, 24),
            ("GET", "single-msg.tgm", "bytes=999999-9999999", 416, 0),
            ("GET", "does-not-exist.tgm", None, 404, 0),
            ("GET", "../../etc/passwd", None, 404, 0),
        ],
        ids=["head", "whole-file", "range", "unsatisfiable", "unknown", "traversal"],
    )
    def test_entry_is_logged_before_the_answer(
        self,
        monkeypatch,
        method: str,
        fixture: str,
        range_header: str | None,
        status: int,
        response_bytes: int | None,
    ) -> None:
        gate = _Gate(monkeypatch, mock_server._ServerState, "append")
        with MockServer(_FIXTURES_DIR) as server:
            sock = _send_request(
                server, method, "unit-test-before", range_header, fixture
            )
            assert gate.entered.wait(_HTTP_TIMEOUT)
            answered_before_logged = _answer_waiting(sock)
            gate.release.set()
            answer = _read_to_close(sock)

            assert not answered_before_logged
            assert int(answer.split()[1]) == status
            if response_bytes is None:
                response_bytes = (_FIXTURES_DIR / fixture).stat().st_size
            (record,) = server.log_for("unit-test-before")
            assert (record.method, record.status, record.response_bytes) == (
                method,
                status,
                response_bytes,
            )

    def test_log_order_is_arrival_order(self, monkeypatch) -> None:
        # The first request to arrive is the last to be answered.
        gate = _Gate(monkeypatch, mock_server._Handler, "_fixture_is_safe")
        with MockServer(_FIXTURES_DIR) as server:
            first = _send_request(server, "GET", "unit-test-arrival", "bytes=0-23")
            assert gate.entered.wait(_HTTP_TIMEOUT)
            second = _send_request(server, "GET", "unit-test-arrival", "bytes=24-47")
            _read_to_close(second)
            gate.release.set()
            _read_to_close(first)

            ranges = [r.range_header for r in server.log_for("unit-test-arrival")]
            assert ranges == ["bytes=0-23", "bytes=24-47"]

    def test_request_on_a_closed_connection_is_logged(self, monkeypatch) -> None:
        gate = _Gate(monkeypatch, mock_server._Handler, "_fixture_is_safe")
        logged = threading.Event()
        append = mock_server._ServerState.append

        def append_and_signal(*args: object) -> None:
            append(*args)
            logged.set()

        monkeypatch.setattr(mock_server._ServerState, "append", append_and_signal)
        with MockServer(_FIXTURES_DIR) as server:
            sock = _send_request(server, "GET", "unit-test-closed", "bytes=0-23")
            assert gate.entered.wait(_HTTP_TIMEOUT)
            sock.close()
            gate.release.set()
            assert logged.wait(_HTTP_TIMEOUT)

            (record,) = server.log_for("unit-test-closed")
            assert (record.status, record.response_bytes) == (206, 24)


class TestDuplicateRunIdGuard:
    def test_rejects_duplicates(self) -> None:
        case = DriverCase(fixture="single-msg", language="rust", op="open")
        with pytest.raises(ValueError, match="duplicate run_id"):
            _check_no_duplicate_run_ids([case, case])

    def test_accepts_unique_cases(self) -> None:
        cases = [
            DriverCase(fixture="single-msg", language="rust", op="open"),
            DriverCase(fixture="single-msg", language="ts", op="open"),
        ]
        _check_no_duplicate_run_ids(cases)


class TestSchemaContract:
    @pytest.fixture(scope="class")
    def schema(self) -> dict:
        return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))

    def test_schema_is_valid_json(self, schema: dict) -> None:
        assert schema["title"] == "Remote parity scan event"
        required = set(schema["required"])
        assert required == {
            "run_id",
            "scan_round",
            "direction",
            "category",
            "logical_range",
            "physical_requests",
            "role",
        }

    def test_classified_event_serialises_to_required_shape(self, schema: dict) -> None:
        from run_parity import ScanEvent

        event = ScanEvent(
            run_id="unit-test-shape",
            scan_round=0,
            direction="forward",
            category="scan",
            logical_range=(0, PREAMBLE_BYTES),
            physical_requests=({"method": "GET", "headers": {}, "status": 206},),
        )
        rendered = event.to_dict()
        assert set(rendered.keys()) == set(schema["required"])
        assert rendered["category"] in schema["properties"]["category"]["enum"]
        assert rendered["direction"] in schema["properties"]["direction"]["enum"]
