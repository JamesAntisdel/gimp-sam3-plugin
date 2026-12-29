"""Daemon hardening tests: HTTP, lifecycle, CLI and paths.

Like ``test_server.py`` they drive a real server
on a real ephemeral port with the stdlib client, or raw sockets where
``http.client`` would refuse to send what a hostile peer sends.

Nothing here needs torch, weights, a GPU or GIMP.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import io
import ipaddress
import json
import logging
import os
import secrets
import socket
import sys
import time
import types

import pytest

import sam3gimpd.jobs as jobs_mod
import sam3gimpd.server as server_mod
from sam3gimpd import cli, paths
from sam3gimpd.engines.stub import StubEngine
from sam3gimpd.jobs import JobManager
from sam3gimpd.server import (
    InstanceLock,
    Sam3dServer,
    parse_point_prompt,
    parse_text_prompt,
    pid_alive,
)
from sam3gimpd.types import (
    API_VERSION,
    ApiError,
    ErrorCode,
    JobState,
    is_valid_nonce,
)


# --------------------------------------------------------------------------- #
# plumbing
# --------------------------------------------------------------------------- #
class Client:
    """One keep-alive ``http.client`` connection with the bearer token."""

    def __init__(self, server: Sam3dServer, token: str = None) -> None:
        self.server = server
        self.token = server.token if token is None else token
        self.conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=20)

    def raw(self, method, path, body=None, headers=None, auth=True):
        head = dict(headers or {})
        if auth and "Authorization" not in head:
            head["Authorization"] = "Bearer " + self.token
        if body is not None and "Content-Length" not in head:
            head["Content-Length"] = str(len(body))
        self.conn.request(method, path, body=body, headers=head)
        response = self.conn.getresponse()
        payload = response.read()
        return response.status, dict(response.getheaders()), payload

    def json(self, method, path, body=None, headers=None, auth=True):
        head = dict(headers or {})
        raw_body = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            head.setdefault("Content-Type", "application/json")
        status, _, payload = self.raw(method, path, raw_body, head, auth)
        return status, json.loads(payload.decode("utf-8")) if payload else None

    def upload(self, width, height, seed=0):
        pixels = bytes(((x * 7 + seed * 31) % 256) for x in range(width * height * 3))
        status, _, payload = self.raw("POST", "/images", pixels, {
            "Content-Type": "application/octet-stream",
            "X-Width": str(width), "X-Height": str(height)})
        return status, json.loads(payload.decode("utf-8")), pixels

    def settle(self, job_id, timeout=20.0):
        """Long-poll the JSON form of a job until it is terminal."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status, body = self.json("GET", "/jobs/%s?wait=2&meta=1" % job_id)
            assert status == 200, body
            if JobState.is_terminal(body["state"]):
                return body
        raise AssertionError("job %s never settled" % job_id)

    def close(self):
        self.conn.close()


@pytest.fixture
def serve(tmp_path):
    """Factory starting a real stub-engine server on 127.0.0.1:0."""
    started = []

    def _make(engine=None, **kwargs):
        kwargs.setdefault("runtime_file", str(tmp_path / "runtime.json"))
        kwargs.setdefault("idle_ttl", 0.0)
        kwargs.setdefault("host", "127.0.0.1")
        server = Sam3dServer(engine=engine or StubEngine(latency_scale=0.0), port=0,
                             **kwargs).start()
        started.append(server)
        return server

    yield _make
    for server in started:
        server.close()


def _eventually(predicate, timeout=5.0, interval=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def _read_until_closed(sock, timeout):
    """Everything the peer sends until it closes, or until ``timeout``.

    Returns ``(data, closed)``: ``closed`` is False when the time ran out first.
    """
    deadline = time.monotonic() + timeout
    data = b""
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return data, False
        sock.settimeout(remaining)
        try:
            chunk = sock.recv(65536)
        except socket.timeout:
            return data, False
        except OSError:
            return data, True
        if not chunk:
            return data, True
        data += chunk


def _exchange(port, payload, timeout=5.0):
    sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        sock.sendall(payload)
        data, closed = _read_until_closed(sock, timeout)
    finally:
        sock.close()
    assert closed, "the server neither answered nor closed within %.0f s" % timeout
    return data


def _parse_response(data):
    head, _, body = data.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        name, _, value = line.partition(":")
        headers[name.strip().lower()] = value.strip()
    return status, headers, body


def _runtime(tmp_path):
    return json.loads((tmp_path / "runtime.json").read_text(encoding="utf-8"))


def _identity(proof_key, nonce):
    return hmac.new(proof_key.encode("utf-8"), b"sam3gimpd-identity:" + nonce.encode("ascii"),
                    hashlib.sha256).hexdigest()


def _nonce_proof(token, nonce):
    return hmac.new(token.encode("utf-8"), b"sam3gimpd-hello:" + nonce.encode("ascii"),
                    hashlib.sha256).hexdigest()


class _SteppedClock:
    """The ``time`` module, except that the wall clock reads ``offset`` s ahead:
    what a suspend/resume or an NTP step looks like to the process."""

    def __init__(self, offset: float) -> None:
        self.offset = offset

    def __getattr__(self, name):
        return getattr(time, name)

    def time(self) -> float:
        return time.time() + self.offset


# --------------------------------------------------------------------------- #
# the identity proof: a key that never travels
# --------------------------------------------------------------------------- #
def test_runtime_json_carries_a_proof_key_that_is_not_the_token(serve, tmp_path):
    serve()
    info = _runtime(tmp_path)
    assert isinstance(info.get("proof_key"), str), info.keys()
    assert len(info["proof_key"]) == 43
    assert info["proof_key"] != info["token"]
    if os.name != "nt":
        assert os.stat(tmp_path / "runtime.json").st_mode & 0o777 == 0o600


def test_hello_answers_a_nonce_with_an_identity_proof(serve, tmp_path):
    """``nonce_proof`` is keyed by the token the client sends in the very same
    request, so whatever holds the port can compute it.  ``identity_proof`` is
    keyed by ``runtime.json``'s ``proof_key``, which no request ever carries."""
    server = serve()
    info = _runtime(tmp_path)
    client = Client(server)
    try:
        for _ in range(2):
            nonce = secrets.token_urlsafe(24)
            status, body = client.json("GET", "/hello", headers={"X-Sam3-Nonce": nonce})
            assert status == 200
            assert body.get("identity_proof") == _identity(info["proof_key"], nonce)
            assert body["nonce_proof"] == _nonce_proof(server.token, nonce)   # kept as is
        status, body = client.json("GET", "/hello")
        assert status == 200 and "identity_proof" not in body
        status, body = client.json("GET", "/hello", headers={"X-Sam3-Nonce": "short"})
        assert status == 200 and "identity_proof" not in body
    finally:
        client.close()


def test_the_proof_key_never_travels(serve, tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger="sam3gimpd")
    server = serve()
    proof_key = _runtime(tmp_path)["proof_key"]
    client = Client(server)
    try:
        nonce = {"X-Sam3-Nonce": secrets.token_urlsafe(24)}
        for method, path in (("GET", "/hello"), ("GET", "/status"), ("GET", "/jobs/j-x"),
                             ("GET", "/nope"), ("DELETE", "/hello")):
            status, headers, payload = client.raw(method, path, headers=nonce)
            assert proof_key not in payload.decode("utf-8"), (method, path)
            assert proof_key not in json.dumps(headers), (method, path)
    finally:
        client.close()
    assert not any(proof_key in r.getMessage() for r in caplog.records)


def test_types_carry_the_identity_proof():
    from sam3gimpd import types as T

    assert T.IDENTITY_PROOF_PREFIX == b"sam3gimpd-identity:"
    assert T.IDENTITY_PROOF_KEY == "identity_proof"
    key, nonce = secrets.token_urlsafe(32), secrets.token_urlsafe(24)
    assert T.identity_proof(key, nonce) == _identity(key, nonce)
    hello = T.HelloResponse(api_version=API_VERSION, sam3d_version="0", engine_mode="stub",
                            device="stub", dtype="float32", identity_proof="ab" * 32)
    assert hello.to_dict()[T.IDENTITY_PROOF_KEY] == "ab" * 32
    assert T.HelloResponse.from_dict(hello.to_dict()).identity_proof == "ab" * 32
    assert "identity_proof" not in T.HelloResponse.from_dict(hello.to_dict()).extra
    runtime = T.RuntimeInfo(port=1, token="t", pid=2, version="v", started_at=0.0,
                            proof_key="k")
    assert runtime.to_dict()["proof_key"] == "k"
    assert T.RuntimeInfo.from_dict(runtime.to_dict()).proof_key == "k"


def test_hello_and_shutdown_skip_the_api_major_check(serve):
    """A plug-in of another major must still be able to identify an old daemon
    and retire it -- but only with the token."""
    server = serve()
    client = Client(server)
    try:
        for sent in ("2.0", "0.9", "zz"):
            status, body = client.json("GET", "/hello", headers={"X-Sam3-Api": sent})
            assert status == 200, (sent, body)
        status, _, _ = client.raw("GET", "/hello", headers={"X-Sam3-Api": "2.0"}, auth=False)
        assert status == 401
        status, body = client.json("GET", "/status", headers={"X-Sam3-Api": "2.0"})
        assert status == 400 and body["error"]["code"] == ErrorCode.VERSION_MISMATCH
        status, _, _ = client.raw("POST", "/shutdown", b"{}",
                                  {"X-Sam3-Api": "2.0", "Content-Type": "application/json"},
                                  auth=False)
        assert status == 401 and not server.shutting_down
        status, body = client.json("POST", "/shutdown", {"grace_ms": 0},
                                   headers={"X-Sam3-Api": "2.0"})
        assert status == 202, body
        assert server.wait_closed(timeout=10.0)
    finally:
        client.close()


def test_doctor_verifies_the_identity_proof(serve, tmp_path, monkeypatch):
    runtime = tmp_path / "runtime.json"
    monkeypatch.setenv(paths.ENV_RUNTIME_FILE, str(runtime))
    server = serve(runtime_file=str(runtime))
    report = cli._query_running_daemon()
    assert report["reachable"] is True, report
    assert report.get("identity") == "verified"
    assert report["status"]["pid"] == os.getpid()
    assert server.proof_key not in json.dumps(report)


def test_doctor_reports_a_process_that_cannot_prove_its_identity(serve, tmp_path,
                                                                     monkeypatch):
    """The process on the port has the token -- it was sent one -- but never
    read runtime.json, so it cannot answer under ``proof_key``."""
    runtime = tmp_path / "runtime.json"
    monkeypatch.setenv(paths.ENV_RUNTIME_FILE, str(runtime))
    serve(runtime_file=str(runtime))
    impostor = serve(write_runtime=False)
    info = json.loads(runtime.read_text(encoding="utf-8"))
    info.update(port=impostor.port, token=impostor.token)
    runtime.write_text(json.dumps(info), encoding="utf-8")
    report = cli._query_running_daemon()
    assert report["reachable"] is False, report
    assert report.get("identity") == "mismatch"
    assert "identity" in report["reason"]
    assert "status" not in report

    # A runtime.json with no proof_key at all cannot be verified either.
    del info["proof_key"]
    runtime.write_text(json.dumps(info), encoding="utf-8")
    report = cli._query_running_daemon()
    assert report["reachable"] is False and report.get("identity") == "unverified"
    assert "proof_key" in report["reason"]


# --------------------------------------------------------------------------- #
# an unauthenticated peer cannot pin connection slots
# --------------------------------------------------------------------------- #
def test_a_refused_request_does_not_wait_for_its_body(serve):
    """A 401 must not drain the body first: with a fresh 15 s per read and no
    total, 32 strangers trickling bytes would hold every slot."""
    server = serve(max_connections=2)
    socks = []
    try:
        for _ in range(2):
            sock = socket.create_connection(("127.0.0.1", server.port), timeout=5)
            sock.sendall(b"POST /hello HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                         b"Content-Length: 65536\r\n\r\n")
            socks.append(sock)
        started = time.monotonic()
        for sock in socks:
            data, closed = _read_until_closed(sock, 3.0)
            assert closed, "a refused request waited for a body it will never use"
            assert data.startswith(b"HTTP/1.1 401"), data[:80]
        assert time.monotonic() - started < 3.0
        assert _eventually(lambda: server._httpd.active_connections == 0)
        client = Client(server)
        try:
            assert client.json("GET", "/hello")[0] == 200
        finally:
            client.close()
    finally:
        for sock in socks:
            sock.close()


def test_draining_an_unused_body_has_one_total_deadline(serve, monkeypatch):
    """An unused body is drained so keep-alive survives -- but a peer that
    trickles it a byte at a time must not hold the connection for ever."""
    monkeypatch.setattr(server_mod, "DRAIN_DEADLINE_S", 0.5, raising=False)
    server = serve()
    sock = socket.create_connection(("127.0.0.1", server.port), timeout=5)
    try:
        sock.sendall(("GET /hello HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      "Authorization: Bearer %s\r\nContent-Length: 1000\r\n\r\n"
                      % server.token).encode("ascii"))
        sock.settimeout(0.1)
        started = time.monotonic()
        got = b""
        while b"\r\n\r\n" not in got and time.monotonic() - started < 4.0:
            try:
                sock.sendall(b"x")
            except OSError:
                break
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            got += chunk
        assert got.startswith(b"HTTP/1.1 200"), "no answer while the body trickled in"
        assert time.monotonic() - started < 3.0
        assert b"connection: close" in got.split(b"\r\n\r\n")[0].lower()
    finally:
        sock.close()


# --------------------------------------------------------------------------- #
# a response write that times out ends the connection, nothing more
# --------------------------------------------------------------------------- #
class BigFrameEngine(StubEngine):
    """Text prompts answer with ``count`` full-canvas masks: a frame far
    larger than the socket buffers on either side can hold."""

    def __init__(self, count: int) -> None:
        super().__init__(latency_scale=0.0)
        self.count = count

    def prompt_text(self, encoded, prompt, progress=None):
        width, height = encoded.canvas.width, encoded.canvas.height
        return [{"score": 0.9 - i * 0.01, "bbox": [0, 0, width, height],
                 "mask": bytes([128 + i]) * (width * height)} for i in range(self.count)]


def _finished_big_job(server):
    client = Client(server)
    try:
        status, accepted, _ = client.upload(1008, 1008)
        assert status == 202, accepted
        status, job = client.json("POST", "/images/%s/text" % accepted["image_id"],
                                  {"request_id": "big", "text": "everything"})
        assert status == 202, job
        assert client.settle(job["job_id"], timeout=60.0)["state"] == JobState.DONE
        return job["job_id"]
    finally:
        client.close()


def _request_job(server, job_id, rcvbuf):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
    sock.connect(("127.0.0.1", server.port))
    sock.sendall(("GET /jobs/%s HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer %s\r\n\r\n"
                  % (job_id, server.token)).encode("ascii"))
    return sock


def _content_length(head):
    for line in head.split(b"\r\n"):
        if line.lower().startswith(b"content-length:"):
            return int(line.split(b":", 1)[1])
    raise AssertionError("no Content-Length in %r" % head[:200])


def test_a_response_write_that_times_out_ends_the_connection_quietly(serve, monkeypatch,
                                                                         caplog):
    """Not an unhandled error: nothing in /status's last_error, and no 500
    envelope written into the half-sent 200 body."""
    caplog.set_level(logging.DEBUG, logger="sam3gimpd")
    server = serve(BigFrameEngine(count=12))
    job_id = _finished_big_job(server)
    monkeypatch.setattr(server_mod, "REQUEST_IO_TIMEOUT_S", 0.3)
    sock = _request_job(server, job_id, rcvbuf=16384)
    try:
        time.sleep(1.5)                      # read nothing: the server's write times out
        data, closed = _read_until_closed(sock, 20.0)
    finally:
        sock.close()
    assert closed
    head, _, body = data.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 200"), head[:80]
    assert server.last_error is None, server.last_error
    assert not any("unhandled error" in r.getMessage() for r in caplog.records)
    assert len(body) < _content_length(head)            # cut off, not finished
    assert b"HTTP/1.1 500" not in body


def test_a_slow_but_steady_reader_gets_the_whole_frame(serve, monkeypatch):
    """The write budget is per write, as API.md §1 says: a large frame goes
    out in pieces, each with its own timeout, not as one sendall that has
    the budget for all of it."""
    server = serve(BigFrameEngine(count=16))
    job_id = _finished_big_job(server)
    monkeypatch.setattr(server_mod, "REQUEST_IO_TIMEOUT_S", 0.75)
    rate = 6.0 * 1024 * 1024                 # bytes per second
    sock = _request_job(server, job_id, rcvbuf=32768)
    try:
        sock.settimeout(5.0)
        started = time.monotonic()
        data = b""
        expected = None
        while time.monotonic() - started < 20.0:
            try:
                chunk = sock.recv(65536)
            except OSError:
                break
            if not chunk:
                break
            data += chunk
            if expected is None and b"\r\n\r\n" in data:
                head = data.split(b"\r\n\r\n", 1)[0]
                expected = len(head) + 4 + _content_length(head)
            if expected is not None and len(data) >= expected:
                break
            ahead = len(data) / rate - (time.monotonic() - started)
            if ahead > 0:
                time.sleep(ahead)
    finally:
        sock.close()
    assert expected is not None
    assert len(data) == expected, "frame cut off at %d of %d bytes" % (len(data), expected)
    assert server.last_error is None


# --------------------------------------------------------------------------- #
# the idle TTL and job retention run on the monotonic clock
# --------------------------------------------------------------------------- #
def test_a_wall_clock_step_does_not_end_the_daemon(serve, monkeypatch):
    monkeypatch.setattr(server_mod, "MONITOR_TICK_S", 0.05)
    server = serve(idle_ttl=1800.0)
    client = Client(server)
    try:
        assert client.json("GET", "/hello")[0] == 200
        monkeypatch.setattr(server_mod, "time", _SteppedClock(3600.0))
        assert not server.wait_closed(timeout=1.0), server.exit_reason
        status, body = client.json("GET", "/status")
        assert status == 200 and body["idle_seconds"] < 60.0
    finally:
        client.close()


def test_the_idle_ttl_still_ends_the_daemon(serve, monkeypatch):
    monkeypatch.setattr(server_mod, "MONITOR_TICK_S", 0.05)
    server = serve(idle_ttl=0.5)
    assert server.wait_closed(timeout=5.0)
    assert server.exit_reason == "idle-timeout"


def test_a_wall_clock_step_does_not_expire_retained_jobs(monkeypatch):
    mgr = JobManager(retain_seconds=120.0, retain_min_jobs=1).start()
    try:
        done = [mgr.submit("pcs", "img-%d" % i, lambda job, progress: None)[0]
                for i in range(4)]
        assert _eventually(lambda: all(mgr.status(j.job_id).state == JobState.DONE
                                       for j in done))
        monkeypatch.setattr(jobs_mod, "time", _SteppedClock(3600.0))
        with mgr._cv:
            mgr._prune_locked()
        assert [mgr.get(j.job_id) is not None for j in done] == [True] * 4
    finally:
        mgr.stop()


# --------------------------------------------------------------------------- #
# a BaseException from a job does not kill the only worker
# --------------------------------------------------------------------------- #
def test_a_base_exception_from_a_job_does_not_kill_the_worker():
    mgr = JobManager().start()
    try:
        def boom(job, progress):
            raise SystemExit("a library called sys.exit()")

        bad, _ = mgr.submit("encode", "img-1", boom, supersedable=False)
        good, _ = mgr.submit("encode", "img-2", lambda job, progress: None,
                             supersedable=False)
        assert _eventually(lambda: mgr.status(good.job_id).state == JobState.DONE,
                           timeout=5.0), mgr.status(good.job_id).state
        failed = mgr.status(bad.job_id)
        assert failed.state == JobState.FAILED
        assert failed.error.code == ErrorCode.INFERENCE_FAILED
        assert "SystemExit" in failed.error.message
        assert mgr._thread.is_alive()
    finally:
        mgr.stop()


def test_an_encode_that_raises_system_exit_fails_alone(serve):
    class Exiting(StubEngine):
        def encode_image(self, image, progress=None):
            if image.width == 16:
                raise SystemExit("some library called sys.exit()")
            return super().encode_image(image, progress)

    server = serve(Exiting(latency_scale=0.0))
    client = Client(server)
    try:
        _, first, _ = client.upload(16, 16)
        assert client.settle(first["job_id"])["state"] == JobState.FAILED
        _, second, _ = client.upload(32, 32)
        assert client.settle(second["job_id"])["state"] == JobState.DONE
    finally:
        client.close()


# --------------------------------------------------------------------------- #
# no trailing newline sneaks past the request-id and nonce patterns
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("request_id", ["r-1\n", "a" * 64 + "\n"])
def test_a_request_id_with_a_trailing_newline_is_refused(request_id):
    with pytest.raises(ApiError) as info:
        parse_text_prompt({"request_id": request_id, "text": "x"})
    assert info.value.code == ErrorCode.BAD_REQUEST
    with pytest.raises(ApiError):
        parse_point_prompt({"request_id": request_id, "points": [{"x": 1, "y": 1}]})


def test_a_newline_request_id_never_reaches_a_response_header(serve):
    server = serve()
    client = Client(server)
    try:
        _, accepted, _ = client.upload(32, 24)
        status, body = client.json("POST", "/images/%s/points" % accepted["image_id"],
                                   {"request_id": "r-1\n", "points": [{"x": 3, "y": 3}]})
        assert status == 400, body
        assert body["error"]["code"] == ErrorCode.BAD_REQUEST
    finally:
        client.close()


def test_a_nonce_with_a_trailing_newline_is_malformed():
    assert is_valid_nonce("a" * 16)
    assert not is_valid_nonce("a" * 16 + "\n")
    assert not is_valid_nonce("a" * 128 + "\n")


# --------------------------------------------------------------------------- #
# a garbled runtime.json does not stop the instance being handed back
# --------------------------------------------------------------------------- #
def test_a_non_numeric_pid_in_runtime_json_does_not_abort_close(serve, tmp_path):
    lock = InstanceLock(tmp_path / "sam3gimpd.lock")
    assert lock.acquire()
    server = serve(lock=lock)
    runtime = tmp_path / "runtime.json"
    runtime.write_text(json.dumps({"pid": "not-a-number", "port": 1, "token": "x"}),
                       encoding="utf-8")
    server.close()
    assert server.wait_closed(0)
    assert not lock.held
    assert (tmp_path / "sam3gimpd.lock").read_text(encoding="ascii") == ""
    # Not a pid we can read is not ours: the file is left for whoever wrote it.
    assert runtime.exists()


def test_a_failing_teardown_step_still_releases_the_instance(serve, tmp_path,
                                                                 monkeypatch):
    lock = InstanceLock(tmp_path / "sam3gimpd.lock")
    assert lock.acquire()
    engine = StubEngine(latency_scale=0.0)
    closed = []
    engine.close = lambda: closed.append(True)
    server = serve(engine, lock=lock)

    def broken():
        raise RuntimeError("the data directory went away")

    monkeypatch.setattr(server, "_remove_runtime", broken)
    try:
        server.close()
    except RuntimeError:
        pass
    assert not lock.held
    assert server.wait_closed(0)
    assert closed == [True]


# --------------------------------------------------------------------------- #
# what a client got wrong is a 400, not an internal error
# --------------------------------------------------------------------------- #
def test_deeply_nested_json_is_invalid_json(serve):
    server = serve()
    client = Client(server)
    try:
        for body in (b"[" * 100000, b'{"a":' * 50000):
            status, _, payload = client.raw("POST", "/images/%s/text" % ("0" * 32), body,
                                            {"Content-Type": "application/json"})
            assert status == 400, payload[:200]
            assert json.loads(payload)["error"]["code"] == ErrorCode.INVALID_JSON
        assert server.last_error is None
    finally:
        client.close()


def test_a_body_that_stalls_is_a_400_that_closes_the_connection(serve, monkeypatch):
    monkeypatch.setattr(server_mod, "REQUEST_IO_TIMEOUT_S", 0.4)
    server = serve()
    data = _exchange(server.port, (
        "POST /images/%s/text HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer %s\r\n"
        "Content-Type: application/json\r\nContent-Length: 1000\r\n\r\n{"
        % ("0" * 32, server.token)).encode("ascii"))
    status, headers, body = _parse_response(data)
    assert status == 400, data[:300]
    assert headers.get("connection") == "close"
    assert json.loads(body)["error"]["code"] == ErrorCode.BAD_REQUEST
    assert server.last_error is None


# --------------------------------------------------------------------------- #
# /status counts what an embedding holds now, not at encode time
# --------------------------------------------------------------------------- #
class GrowingEngine(StubEngine):
    """Reports sizes the way the torch engines do: the PCS half at encode,
    the PVS half added on the first click."""

    def encode_image(self, image, progress=None):
        encoded = super().encode_image(image, progress)
        encoded.put("pcs", encoded.get("pcs"), 1_000_000)
        return encoded

    def prompt_points(self, encoded, prompt, progress=None):
        result = super().prompt_points(encoded, prompt, progress)
        encoded.put("pvs", encoded.get("pvs"), 50_000_000)
        return result


def test_status_counts_the_half_added_on_the_first_click(serve):
    server = serve(GrowingEngine(latency_scale=0.0))
    client = Client(server)
    try:
        _, accepted, pixels = client.upload(32, 24)
        assert client.settle(accepted["job_id"])["state"] == JobState.DONE
        status, before = client.json("GET", "/status")
        assert before["images"][0]["bytes_estimate"] == len(pixels) + 1_000_000
        status, job = client.json("POST", "/images/%s/points" % accepted["image_id"],
                                  {"request_id": "a", "points": [{"x": 3, "y": 3}]})
        assert status == 202, job
        assert client.settle(job["job_id"])["state"] == JobState.DONE
        status, after = client.json("GET", "/status")
        assert after["images"][0]["bytes_estimate"] == len(pixels) + 51_000_000
        assert after["memory"]["cache_bytes_estimate"] == len(pixels) + 51_000_000
    finally:
        client.close()


# --------------------------------------------------------------------------- #
# the monitor thread cannot die quietly
# --------------------------------------------------------------------------- #
def test_pid_alive_says_no_to_a_pid_too_big_for_the_os():
    assert pid_alive(2 ** 40) is False
    assert pid_alive(2 ** 70) is False


def test_a_parent_pid_too_big_for_the_os_ends_the_daemon(serve, monkeypatch):
    monkeypatch.setattr(server_mod, "MONITOR_TICK_S", 0.05)
    server = serve(parent_pid=2 ** 40)
    assert server.wait_closed(timeout=5.0)
    assert server.exit_reason == "parent-exited"


def test_the_monitor_survives_an_exception(serve, monkeypatch, caplog):
    monkeypatch.setattr(server_mod, "MONITOR_TICK_S", 0.05)
    calls = []

    def flaky(pid):
        calls.append(pid)
        if len(calls) == 1:
            raise RuntimeError("transient")
        return True

    monkeypatch.setattr(server_mod, "pid_alive", flaky)
    server = serve(parent_pid=4242, idle_ttl=0.5)
    assert server.wait_closed(timeout=5.0)
    assert server.exit_reason == "idle-timeout"
    assert len(calls) >= 2


# --------------------------------------------------------------------------- #
# the HTTP layer's own refusals are JSON envelopes too
# --------------------------------------------------------------------------- #
def _assert_envelope(data, status, code):
    got, headers, body = _parse_response(data)
    assert got == status, data[:200]
    assert headers.get("content-type", "").startswith("application/json"), headers
    assert headers.get("x-sam3-api") == API_VERSION
    assert headers.get("x-sam3-version")
    assert headers.get("connection") == "close"
    assert int(headers["content-length"]) == len(body)
    envelope = json.loads(body)
    assert set(envelope) == {"error"}
    assert set(envelope["error"]) == {"code", "message", "detail"}
    assert envelope["error"]["code"] == code
    assert isinstance(envelope["error"]["detail"], dict)


def test_an_unknown_method_gets_the_json_envelope(serve):
    server = serve()
    data = _exchange(server.port, ("TRACE /hello HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                                   "Authorization: Bearer %s\r\n\r\n"
                                   % server.token).encode("ascii"))
    _assert_envelope(data, 501, ErrorCode.METHOD_NOT_ALLOWED)


def test_an_oversized_header_gets_the_json_envelope(serve):
    server = serve()
    data = _exchange(server.port, (b"GET /hello HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: "
                                   + b"a" * 70000 + b"\r\n\r\n"))
    _assert_envelope(data, 431, ErrorCode.BAD_REQUEST)


def test_a_garbage_request_line_gets_the_json_envelope(serve):
    server = serve()
    data = _exchange(server.port, b"\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03\r\n\r\n")
    _assert_envelope(data, 400, ErrorCode.BAD_REQUEST)


# --------------------------------------------------------------------------- #
# a peer cannot write lines into the log
# --------------------------------------------------------------------------- #
def test_a_percent_encoded_newline_cannot_forge_a_log_line(serve, caplog):
    caplog.set_level(logging.DEBUG, logger="sam3gimpd")
    server = serve()
    _exchange(server.port, b"GET /x%0aFORGED%20sam3gimpd%20compromised HTTP/1.1\r\n"
                           b"Host: 127.0.0.1\r\n\r\n")
    messages = [r.getMessage() for r in caplog.records if r.name.startswith("sam3gimpd")]
    assert any("refused" in m and "FORGED" in m for m in messages), messages
    assert not any("\n" in m for m in messages), [m for m in messages if "\n" in m]


# --------------------------------------------------------------------------- #
# the Hugging Face token stays off the command line
# --------------------------------------------------------------------------- #
@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    calls = []
    module = types.ModuleType("huggingface_hub")

    def snapshot_download(repo_id, token=None, local_dir=None, revision=None,
                          ignore_patterns=None):
        calls.append({"repo_id": repo_id, "token": token, "ignore": ignore_patterns})
        return str(tmp_path / "snapshot")

    module.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    return calls


def test_a_token_on_the_command_line_still_works_but_is_warned_about(fake_hub, capsys):
    assert cli.main(["download", "--token", "hf_visible"]) == 0
    assert fake_hub[-1]["token"] == "hf_visible"
    err = capsys.readouterr().err
    assert "warning" in err.lower() and "HF_TOKEN" in err
    assert "hf_visible" not in err


def test_the_download_leaves_out_the_original_checkpoint(fake_hub):
    """sam3.pt is 3.4 GB beside the 3.4 GB of model.safetensors the daemon loads."""
    from fnmatch import fnmatch

    assert cli.main(["download"]) == 0
    repo = ["sam3.pt", "pytorch_model.bin", "model.safetensors", "config.json",
            "processor_config.json", "tokenizer.json", "merges.txt"]
    fetched = [f for f in repo if not any(fnmatch(f, p) for p in fake_hub[-1]["ignore"] or [])]
    assert fetched == repo[2:]


def test_the_token_can_come_from_standard_input(fake_hub, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("hf_from_stdin\n"))
    assert cli.main(["download", "--token-stdin"]) == 0
    assert fake_hub[-1]["token"] == "hf_from_stdin"
    err = capsys.readouterr().err
    assert "hf_from_stdin" not in err and "warning" not in err.lower()


def test_hf_token_in_the_environment_needs_no_flag(fake_hub, monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", "hf_env")
    assert cli.main(["download"]) == 0
    assert fake_hub[-1]["token"] == "hf_env"
    assert "warning" not in capsys.readouterr().err.lower()


def test_the_hints_recommend_the_environment(fake_hub, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_try_factories", lambda *a, **k: None)
    with pytest.raises(SystemExit) as info:
        cli.resolve_engine(stub=False)
    assert "download --token" not in str(info.value)
    assert "HF_TOKEN" in str(info.value)

    def gated(**_kwargs):
        raise RuntimeError("403 Client Error: access to model facebook/sam3 is restricted")

    monkeypatch.setattr(sys.modules["huggingface_hub"], "snapshot_download", gated)
    assert cli.main(["download"]) == 3
    err = capsys.readouterr().err
    assert "--token hf_" not in err
    assert "HF_TOKEN" in err


# --------------------------------------------------------------------------- #
# prompt coordinates stay on the image they refer to
# --------------------------------------------------------------------------- #
class RecordingEngine(StubEngine):
    """The stub, keeping every prompt object it was handed."""

    def __init__(self) -> None:
        super().__init__(latency_scale=0.0)
        self.prompts = []

    def prompt_text(self, encoded, prompt, progress=None):
        self.prompts.append(prompt)
        return super().prompt_text(encoded, prompt, progress)

    def prompt_points(self, encoded, prompt, progress=None):
        self.prompts.append(prompt)
        return super().prompt_points(encoded, prompt, progress)


def test_points_off_the_image_are_bad_requests(serve):
    """``1e39`` is finite as a double and infinite in float32; anything past
    65504 is infinite in float16.  Neither may reach the model."""
    engine = RecordingEngine()
    server = serve(engine)
    client = Client(server)
    try:
        _, accepted, _ = client.upload(32, 24)
        url = "/images/%s/points" % accepted["image_id"]
        for point in ({"x": 1e39, "y": 3}, {"x": 70000.0, "y": 3}, {"x": 3, "y": -50},
                      {"x": 3, "y": 1e39}, {"x": 40, "y": 3}, {"x": -1.5, "y": 3}):
            status, body = client.json("POST", url, {"request_id": "r",
                                                     "points": [dict(point, label=1)]})
            assert status == 400, (point, body)
            assert body["error"]["code"] == ErrorCode.BAD_REQUEST
        for box in ([100, 100, 200, 200], [-50, -50, -10, -10], [32, 0, 64, 24],
                    [-10, 0, 0.5, 10]):                 # the last is under a pixel once clipped
            status, body = client.json("POST", url, {"request_id": "r", "box": box})
            assert status == 400, (box, body)
            assert body["error"]["code"] == ErrorCode.BAD_REQUEST
        status, body = client.json("POST", "/images/%s/text" % accepted["image_id"],
                                   {"request_id": "r", "text": "x",
                                    "boxes": [{"box": [40, 30, 50, 40]}]})
        assert status == 400, body
        assert engine.prompts == []
    finally:
        client.close()


def test_boxes_are_clipped_and_edge_points_clamped(serve):
    engine = RecordingEngine()
    server = serve(engine)
    client = Client(server)
    try:
        _, accepted, _ = client.upload(32, 24)
        image_id = accepted["image_id"]
        status, job = client.json("POST", "/images/%s/points" % image_id, {
            "request_id": "r1", "box": [-10, -10, 1e39, 12],
            "points": [{"x": 32, "y": 24}, {"x": 32.5, "y": -0.5, "label": 0}]})
        assert status == 202, job
        assert client.settle(job["job_id"])["state"] == JobState.DONE
        prompt = engine.prompts[-1]
        assert prompt.box == [0.0, 0.0, 32.0, 12.0]
        assert [(p.x, p.y, p.label) for p in prompt.points] == [(32.0, 24.0, 1),
                                                                (32.0, 0.0, 0)]
        status, job = client.json("POST", "/images/%s/text" % image_id, {
            "request_id": "r2", "text": "x",
            "boxes": [{"box": [-5, 2, 1e39, 1e39], "label": 1}]})
        assert status == 202, job
        assert client.settle(job["job_id"])["state"] == JobState.DONE
        assert engine.prompts[-1].boxes == [{"box": [0.0, 2.0, 32.0, 24.0], "label": 1}]
    finally:
        client.close()


# --------------------------------------------------------------------------- #
# Windows: a parent we may not open is still alive (simulated)
# --------------------------------------------------------------------------- #
class _FakeKernel32:
    """Just enough of kernel32 for ``_pid_alive_windows``."""

    STILL_ACTIVE = 259

    def __init__(self, handle, last_error=0, exit_code=STILL_ACTIVE):
        self.handle = handle
        self.last_error = last_error
        self.exit_code = exit_code
        kernel = self

        def OpenProcess(access, inherit, pid):  # noqa: N802
            return kernel.handle

        def GetExitCodeProcess(handle, code_ref):  # noqa: N802
            code_ref._obj.value = kernel.exit_code
            return 1

        def CloseHandle(handle):  # noqa: N802
            return 1

        def GetLastError():  # noqa: N802
            return kernel.last_error

        self.OpenProcess = OpenProcess
        self.GetExitCodeProcess = GetExitCodeProcess
        self.CloseHandle = CloseHandle
        self.GetLastError = GetLastError


def _fake_windows(monkeypatch, kernel):
    import ctypes

    monkeypatch.setattr(ctypes, "WinDLL", lambda name, **kwargs: kernel, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: kernel.last_error, raising=False)


def test_windows_access_denied_means_alive(monkeypatch):
    kernel = _FakeKernel32(handle=0, last_error=5)          # ERROR_ACCESS_DENIED
    _fake_windows(monkeypatch, kernel)
    assert server_mod._pid_alive_windows(4242) is True
    kernel.last_error = 87                                  # ERROR_INVALID_PARAMETER
    assert server_mod._pid_alive_windows(4242) is False
    kernel.handle, kernel.last_error = 1234, 0
    assert server_mod._pid_alive_windows(4242) is True
    kernel.exit_code = 0
    assert server_mod._pid_alive_windows(4242) is False


def test_a_parent_we_may_not_open_keeps_the_daemon(monkeypatch):
    kernel = _FakeKernel32(handle=0, last_error=5)
    _fake_windows(monkeypatch, kernel)
    monkeypatch.setattr(server_mod, "os", types.SimpleNamespace(name="nt"))
    assert server_mod.pid_alive(4242) is True


# --------------------------------------------------------------------------- #
# Windows: removing runtime.json survives a reader holding it (simulated)
# --------------------------------------------------------------------------- #
def test_remove_quiet_retries_a_sharing_violation(tmp_path, monkeypatch):
    target = tmp_path / "runtime.json"
    target.write_text("{}", encoding="utf-8")
    calls = []
    real_remove = os.remove

    def flaky(path):
        calls.append(path)
        if len(calls) < 3:
            raise PermissionError(13, "sharing violation")
        return real_remove(path)

    monkeypatch.setattr(paths.os, "remove", flaky)
    monkeypatch.setattr(paths, "REPLACE_RETRY_S", 0.0)
    assert paths.remove_quiet(target) is True
    assert not target.exists()
    assert len(calls) == 3


def test_remove_quiet_gives_up_after_the_same_budget(tmp_path, monkeypatch):
    target = tmp_path / "runtime.json"
    target.write_text("{}", encoding="utf-8")
    calls = []

    def locked(path):
        calls.append(path)
        raise PermissionError(13, "sharing violation")

    monkeypatch.setattr(paths.os, "remove", locked)
    monkeypatch.setattr(paths, "REPLACE_RETRY_S", 0.0)
    assert paths.remove_quiet(target) is False
    assert len(calls) == paths.REPLACE_ATTEMPTS


# --------------------------------------------------------------------------- #
# runtime.json names the address that was bound, never a name
# --------------------------------------------------------------------------- #
def test_runtime_json_records_the_address_actually_bound(serve, tmp_path):
    server = serve(host="localhost")
    info = _runtime(tmp_path)
    assert info["host"] == "127.0.0.1", info["host"]
    assert ipaddress.ip_address(info["host"]).is_loopback
    socket.create_connection((info["host"], info["port"]), timeout=2).close()
    assert info["port"] == server.port


# --------------------------------------------------------------------------- #
# a small unread body is read before a close, so the reply is not lost to a reset
# --------------------------------------------------------------------------- #
def _reply_then_socket_error(server, request_line, headers, body):
    head = "".join("%s: %s\r\n" % item for item in dict(
        {"Host": "127.0.0.1:%d" % server.port, "Authorization": "Bearer " + server.token,
         "Content-Length": str(len(body))}, **headers).items())
    sock = socket.create_connection(("127.0.0.1", server.port), timeout=10)
    try:
        sock.sendall(("%s\r\n%s\r\n" % (request_line, head)).encode("ascii") + body)
        data, closed = _read_until_closed(sock, 5.0)
        time.sleep(0.2)                        # a reset trails the reply
        return data, closed, sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
    finally:
        sock.close()


_UNREAD = b"x" * (32 * 1024)                   # under DRAIN_LIMIT_BYTES

linux_only = pytest.mark.skipif(sys.platform != "linux",
                                reason="reads the reset from SO_ERROR as Linux reports it")


@linux_only
def test_a_client_that_asks_to_close_is_not_reset(serve):
    """``urllib`` sends ``Connection: close`` with every request."""
    server = serve()
    data, closed, error = _reply_then_socket_error(
        server, "POST /nope HTTP/1.1",
        {"Connection": "close", "Content-Type": "application/json"}, _UNREAD)
    assert data.startswith(b"HTTP/1.1 404") and b'"not_found"' in data
    assert closed and error == 0, "the daemon reset the connection (errno %d)" % error


@linux_only
def test_an_upload_refused_before_its_body_is_read_is_not_reset(serve):
    server = serve()
    data, closed, error = _reply_then_socket_error(
        server, "POST /images HTTP/1.1",
        {"Content-Type": "application/octet-stream", "X-Width": "64", "X-Height": "64"},
        _UNREAD)
    assert data.startswith(b"HTTP/1.1 400") and b'"payload_size_mismatch"' in data
    assert closed and error == 0, "the daemon reset the connection (errno %d)" % error
