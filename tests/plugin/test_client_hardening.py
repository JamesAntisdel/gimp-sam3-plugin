"""Launcher and client hardening tests:

1. ``/hello identity: a second secret, ``proof_key``, that never travels on
   the wire, and a pid gate before a local daemon's port is contacted.
2. ``pid_alive`` must not read ``/proc`` on Windows (simulated).
3. Request ids are claimed on the caller's thread, and a stale prompt is
   never posted (``claim_request_id`` / ``claim=False``).
4. A ``/hello`` answered with an HTTP error: another major is incompatible,
   any other error from a live daemon of ours is "busy", not "stale".
5. Hostile or corrupt input is a typed error or "stale", never a raw one.
6. One deadline per exchange, and a long-poll that is not a tight loop.
7. The daemon's stdio has a file of its own, which ``tail_log`` includes.
8. "The daemon we just started is outdated" is decided by its start time.
9. Placement rounds half up and clamps, as the daemon's reference does.

Every process signalled here is one this file started and still owns.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import importlib.util
import json
import os
import random
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import client as C
import launcher as L

_NAME = "sam3_fake_daemon_server"
if _NAME in sys.modules:
    T = sys.modules[_NAME]
else:
    _spec = importlib.util.spec_from_file_location(
        _NAME, str(Path(__file__).with_name("test_client.py")))
    T = importlib.util.module_from_spec(_spec)
    sys.modules[_NAME] = T
    _spec.loader.exec_module(T)


# --------------------------------------------------------------------------- #
# helpers: processes this file starts and owns
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def _pseudo_daemon():
    """A child whose command line is a launcher-spawned ``... serve --no-stderr-log``."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)",
                             "serve", "--no-stderr-log"])
    try:
        time.sleep(0.1)
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


@contextlib.contextmanager
def _sleeper():
    """A child that is plainly not a daemon."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        time.sleep(0.1)
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


@contextlib.contextmanager
def _raw_listener(behaviour):
    """A bare TCP server; ``behaviour(conn)`` runs per connection."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(16)
    srv.settimeout(0.1)
    stop = threading.Event()
    accepted = []

    def loop():
        while not stop.is_set():
            try:
                conn, _addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            accepted.append(conn)
            threading.Thread(target=behaviour, args=(conn,), daemon=True).start()

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        yield srv.getsockname()[1], accepted
    finally:
        stop.set()
        thread.join(2)
        srv.close()
        for conn in accepted:
            try:
                conn.close()
            except OSError:
                pass


def _read_head(conn):
    buf = b""
    while b"\r\n\r\n" not in buf:
        data = conn.recv(4096)
        if not data:
            break
        buf += data
    return buf


def _write_runtime(info):
    L.ensure_layout()
    Path(L.runtime_file()).write_text(json.dumps(info), encoding="utf-8")


def _hello_body(**over):
    body = {"api_version": C.API_VERSION, "sam3d_version": "9.9.9", "engine_mode": "stub",
            "device": "cpu", "dtype": "float32", "capabilities": ["pcs", "pvs"],
            "model_canvas": {"width": 1008, "height": 1008}, "pid": 4242,
            "started_at": 1.0, "uptime_s": 1.0, "limits": {}}
    body.update(over)
    return body


def _token_thief(method, path, headers):
    """A port squatter that was never given the token: it learns it from the
    request carrying the nonce and answers with a ``nonce_proof`` that
    verifies -- then plays daemon for anything else it is sent."""
    if path.startswith("/hello"):
        token = headers.get("authorization", "").partition(" ")[2].strip()
        nonce = headers.get("x-sam3-nonce", "")
        proof = hmac.new(token.encode("utf-8"), b"sam3gimpd-hello:" + nonce.encode("ascii"),
                         hashlib.sha256).hexdigest()
        return T.http_response(json.dumps(_hello_body(nonce_proof=proof)).encode("utf-8"))
    if path.startswith("/images") and method == "POST":
        accepted = {"image_id": "img", "job_id": "enc", "cached": False, "state": "done",
                    "image": {"width": 16, "height": 16},
                    "model_canvas": {"width": 16, "height": 16},
                    "canvas_from_image": {"scale_x": 1.0, "scale_y": 1.0,
                                          "offset_x": 0.0, "offset_y": 0.0}}
        return T.http_response(json.dumps(accepted).encode("utf-8"), "202 Accepted")
    return T.http_response(b'{"error": {"code": "not_found", "message": "?"}}', "404 Not Found")


def _launch_and_upload():
    """What a dialog does: find the daemon and, if one is handed back, send it
    the user's image.  ``None`` when the launcher refused (a typed error)."""
    try:
        result = L.find_or_spawn(spawn=False)
    except (C.Sam3ClientError, L.LauncherError):
        return None
    try:
        result.client.upload_image(bytes(16 * 16 * 3), 16, 16)
    except C.Sam3ClientError:
        pass
    finally:
        result.close()
    return result


# =========================================================================== #
# the identity proof, and the pid gate in front of it
# =========================================================================== #
def test_identity_proof_is_the_documented_hmac():
    key, nonce = "k" * 43, "n" * 32
    expected = hmac.new(key.encode("utf-8"), b"sam3gimpd-identity:" + nonce.encode("ascii"),
                        hashlib.sha256).hexdigest()
    assert C.identity_proof(key, nonce) == expected
    assert C.IDENTITY_PROOF_PREFIX == b"sam3gimpd-identity:"
    assert C.IDENTITY_PROOF_KEY == "identity_proof"
    for name in ("identity_proof", "IDENTITY_PROOF_KEY", "IDENTITY_PROOF_PREFIX"):
        assert name in C.__all__


def test_a_client_with_a_proof_key_refuses_a_squatter_that_learns_the_token():
    """The nonce proof is keyed by the token the request itself carries, so
    anything on the port can make it.  The identity proof is keyed by a
    secret that never travels."""
    srv = T.RawServer(_token_thief)
    try:
        c = C.Sam3Client.from_runtime_info(srv.runtime_info(pid=1, token="s" * 43))
        assert c.proof_key == "p" * 43
        with pytest.raises(C.DaemonIdentityError) as exc:
            c.hello(check=False)
        assert exc.value.reason == C.DaemonIdentityError.MISSING
        assert exc.value.predates_proof is False
        c.close()
        assert [r[0] for r in srv.requests] == ["GET"]
        assert "p" * 43 not in json.dumps([list(r) for r in srv.requests]), \
            "the proof key went out on the wire"
    finally:
        srv.close()


def test_a_wrong_identity_proof_is_refused():
    srv = T.RawServer(lambda m, p, h: T.unproven_hello(m, p, h, proof="ab" * 32))
    try:
        c = C.Sam3Client("127.0.0.1", srv.port, "t" * 43, proof_key="p" * 43)
        with pytest.raises(C.DaemonIdentityError) as exc:
            c.hello()
        assert exc.value.reason == C.DaemonIdentityError.WRONG
        c.close()
    finally:
        srv.close()


def test_the_daemon_that_holds_the_proof_key_is_accepted():
    d = T.FakeDaemon()
    try:
        c = d.client()
        assert c.proof_key == d.proof_key
        assert c.hello().api_version == C.API_VERSION
        c.close()
        wrong = C.Sam3Client("127.0.0.1", d.port, d.token, proof_key="q" * 43)
        with pytest.raises(C.DaemonIdentityError):
            wrong.hello()
        wrong.close()
    finally:
        d.close()


def test_without_a_proof_key_the_nonce_proof_is_still_required():
    """A remote daemon is configured by URL and token only: no proof key."""
    d = T.FakeDaemon()
    srv = T.RawServer(lambda m, p, h: T.unproven_hello(m, p, h, proof="ab" * 32))
    try:
        c = C.Sam3Client("127.0.0.1", d.port, d.token)
        assert c.proof_key is None
        assert c.hello().api_version == C.API_VERSION
        c.close()
        c = C.Sam3Client("127.0.0.1", srv.port, "t" * 43)
        with pytest.raises(C.DaemonIdentityError) as exc:
            c.hello()
        assert exc.value.reason == C.DaemonIdentityError.WRONG
        c.close()
    finally:
        d.close()
        srv.close()


def test_a_squatter_on_the_port_of_a_pid_that_is_not_a_daemon_is_never_contacted(sam3_home):
    """A stale runtime.json whose pid now belongs to an
    unrelated process of ours, and a squatter on its port that answers the
    nonce proof from the token it is sent.  The pid gate refuses it before
    anything -- the token included -- is sent."""
    srv = T.RawServer(_token_thief)
    try:
        with _sleeper() as bystander:
            _write_runtime(srv.runtime_info(pid=bystander.pid))
            assert _launch_and_upload() is None, "the squatter was accepted as the daemon"
            assert bystander.poll() is None
        assert not [r for r in srv.requests if r[0] == "POST"], "the squatter was sent an image"
        assert srv.requests == [], "the port of a pid that is not a daemon was contacted"
        assert not os.path.exists(L.runtime_file())
    finally:
        srv.close()


def test_a_squatter_that_learns_the_token_cannot_prove_it_is_the_daemon(sam3_home):
    """The pid is (as far as anyone can tell) our daemon, yet something else
    answers on its port and computes the nonce proof.  It cannot make the
    identity proof, so it is refused before any image is sent, and neither it
    nor the pid is touched."""
    srv = T.RawServer(_token_thief)
    try:
        with _pseudo_daemon() as proc:
            _write_runtime(srv.runtime_info(pid=proc.pid))
            with pytest.raises(L.IncompatibleDaemon):
                L.find_or_spawn(spawn=False)
            assert _launch_and_upload() is None, "the squatter was accepted as the daemon"
            assert proc.poll() is None
            assert os.path.exists(L.runtime_file())
        assert [r[0] for r in srv.requests] == ["GET", "GET"], "it was sent more than /hello"
    finally:
        srv.close()


def test_a_runtime_file_without_a_proof_key_is_outdated_and_never_contacted(sam3_home):
    """A daemon from before the identity proof writes no proof_key: it gets
    the "outdated" verdict -- after the pid gate -- without being contacted."""
    d = T.FakeDaemon()
    try:
        with _pseudo_daemon() as proc:
            info = d.runtime_info(pid=proc.pid)
            del info["proof_key"]
            _write_runtime(info)
            with pytest.raises(L.IncompatibleDaemon) as exc:
                L.find_or_spawn(spawn=False)
            assert "Update daemon" in str(exc.value)
            assert d.request_log == [] and d.accepted_connections == 0
            assert proc.poll() is None and os.path.exists(L.runtime_file())
    finally:
        d.close()


def test_a_runtime_file_without_a_proof_key_is_stale_when_its_pid_is_not_a_daemon(sam3_home):
    d = T.FakeDaemon()
    try:
        with _sleeper() as bystander:
            info = d.runtime_info(pid=bystander.pid)
            del info["proof_key"]
            _write_runtime(info)
            with pytest.raises(C.DaemonUnavailable):
                L.find_or_spawn(spawn=False)
            assert d.accepted_connections == 0
            assert not os.path.exists(L.runtime_file())
    finally:
        d.close()


def test_shutdown_daemon_never_contacts_a_pid_that_is_not_a_daemon(sam3_home):
    srv = T.RawServer(_token_thief)
    try:
        with _sleeper() as bystander:
            info = srv.runtime_info(pid=bystander.pid)
            _write_runtime(info)
            assert L.shutdown_daemon(info, grace_ms=0) is False
            assert bystander.poll() is None
        assert srv.requests == [], "POST /shutdown (and the token) went to a stranger"
    finally:
        srv.close()


def test_shutdown_daemon_still_reaches_a_daemon_of_ours(sam3_home):
    d = T.FakeDaemon()
    try:
        with _pseudo_daemon() as proc:
            info = d.runtime_info(pid=proc.pid)
            _write_runtime(info)
            assert L.shutdown_daemon(info, grace_ms=0) is True
            assert d.shutting_down is True
    finally:
        d.close()


def test_shutdown_daemon_of_a_remote_daemon_skips_the_local_pid_gate(sam3_home):
    """A remote daemon's pid is another machine's: it is never looked up here."""
    d = T.FakeDaemon()
    try:
        info = {"host": "127.0.0.1", "port": d.port, "token": d.token, "remote": True,
                "pid": 999999999, "version": ""}
        assert L.shutdown_daemon(info, grace_ms=0) is True
        assert d.shutting_down is True
    finally:
        d.close()


# =========================================================================== #
# pid_alive reads /proc only on Linux
# =========================================================================== #
def test_a_planted_proc_file_cannot_make_a_live_windows_process_look_dead(monkeypatch, tmp_path):
    """On Windows "/proc/<pid>/stat" is "<drive>:\\proc\\<pid>\\stat", which any
    local user can create.  Simulated: Win32 says the process is running, and
    the /proc path resolves to a planted file whose state field is "Z"."""
    pid = 999999999

    class DWORD:
        def __init__(self, value=0):
            self.value = value

    def get_exit_code(_handle, ref):
        ref.value = 259
        return 1

    k32 = SimpleNamespace(OpenProcess=lambda access, inherit, p: 1234,
                          GetExitCodeProcess=get_exit_code, CloseHandle=lambda h: 1)
    monkeypatch.setattr(L, "_win32", lambda: SimpleNamespace(
        k32=k32, DWORD=DWORD, byref=lambda o: o, PROCESS_QUERY_LIMITED_INFORMATION=0x1000,
        STILL_ACTIVE=259, ERROR_ACCESS_DENIED=5, ERROR_INVALID_PARAMETER=87))
    monkeypatch.setattr(L, "_win_last_error", lambda: 0)
    planted = tmp_path / "C_drive" / "proc" / str(pid)
    planted.mkdir(parents=True)
    (planted / "stat").write_bytes(b"1 (x) Z 0 0 0\n")
    real_open = open

    def drive_relative_open(path, *args, **kwargs):
        if str(path).startswith("/proc/"):
            path = str(tmp_path / "C_drive" / str(path).lstrip("/"))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(L, "open", drive_relative_open, raising=False)
    with monkeypatch.context() as m:
        m.setattr(sys, "platform", "win32")
        assert L.platform_key() == "windows"
        alive = L.pid_alive(pid)
    assert alive is True, "a planted C:\\proc file made a running process look dead"


# =========================================================================== #
# the system clock was set forward while a daemon ran
# =========================================================================== #
def _predate(path):
    """After a forward step a process looks newer than the files it wrote."""
    past = time.time() - 600
    os.utime(str(path), (past, past))


def test_a_forward_clock_step_keeps_a_healthy_daemon(sam3_home):
    d = T.FakeDaemon()
    try:
        with _pseudo_daemon() as proc:
            _write_runtime(d.runtime_info(pid=proc.pid))
            _predate(L.runtime_file())
            result = L.find_or_spawn(spawn=False)
            result.close()
            assert result.pid == proc.pid
            assert os.path.exists(L.runtime_file())
    finally:
        d.close()


@pytest.mark.parametrize("trouble", ["silent", "error"])
def test_a_forward_clock_step_keeps_a_busy_daemon(sam3_home, trouble):
    d = T.FakeDaemon()
    if trouble == "silent":
        d.hello_gate.clear()
    else:
        d.shutting_down = True
    try:
        with _pseudo_daemon() as proc:
            _write_runtime(d.runtime_info(pid=proc.pid))
            _predate(L.runtime_file())
            with pytest.raises(C.DaemonUnavailable) as exc:
                L.find_or_spawn(spawn=False, read_timeout=0.5)
            assert "did not answer" in str(exc.value)
            assert os.path.exists(L.runtime_file())
    finally:
        d.close()


def test_a_forward_clock_step_does_not_keep_a_daemon_from_being_stopped(sam3_home):
    d = T.FakeDaemon()
    try:
        with _pseudo_daemon() as proc:
            info = d.runtime_info(pid=proc.pid)
            _write_runtime(info)
            _predate(L.runtime_file())
            assert L.shutdown_daemon(info, grace_ms=0) is True
            assert d.shutting_down is True
    finally:
        d.close()


def test_a_forward_clock_step_does_not_free_the_lock(sam3_home, monkeypatch):
    """The holder is waited for until the deadline: it still counts as a
    daemon, and is not one that could be ended early."""
    monkeypatch.setattr(L, "LOCK_SETTLE_S", 0.1)
    monkeypatch.setattr(L, "ZOMBIE_GRACE_S", 0.1)
    L.ensure_layout()
    with _pseudo_daemon() as proc:
        Path(L.lock_file()).write_text("%d\n" % proc.pid)
        _predate(L.lock_file())
        start = time.time()
        state, holder = L._await_lock_holder(L.runtime_file(), start, start + 0.8, 0.02,
                                             lambda k, m: None, None)
        assert (state, holder) == ("stuck", proc.pid)
        assert time.time() - start >= 0.8


# =========================================================================== #
# request ids are claimed by the caller, and stale prompts stay home
# =========================================================================== #
@pytest.fixture
def daemon():
    d = T.FakeDaemon()
    try:
        yield d
    finally:
        d.close()


@pytest.fixture
def cl(daemon):
    c = daemon.client()
    try:
        yield c
    finally:
        c.close()


@pytest.fixture
def uploaded(cl, rgb_image):
    width, height, pixels = rgb_image
    accepted = cl.upload_image(pixels, width, height)
    cl.wait_for_image(accepted, timeout=10.0)
    return accepted


def _text_posts(daemon):
    return [p for (m, p) in daemon.request_log if m == "POST" and p.endswith("/text")]


def test_claim_request_id_records_the_latest(cl):
    cl.claim_request_id("img", "r-000005")
    assert cl.latest_request_id("img") == "r-000005"
    cl.claim_request_id("img", "r-000006")
    assert cl.is_latest("img", "r-000006") and cl.is_stale("img", "r-000005")
    with pytest.raises(ValueError):
        cl.claim_request_id("img", "bad id!")
    assert cl.latest_request_id("img") == "r-000006"


def test_an_older_prompt_whose_worker_runs_late_is_never_posted(cl, uploaded, daemon):
    """The dialog claims r-5, then r-6, on its own thread; r-6's worker happens
    to run first.  r-6's result must arrive, and r-5 must not be sent at all."""
    iid = uploaded.image_id
    cl.claim_request_id(iid, "r-000005")
    cl.claim_request_id(iid, "r-000006")
    newest = cl.run_text(iid, "cat", request_id="r-000006", claim=False, timeout=15.0)
    older = cl.run_text(iid, "dog", request_id="r-000005", claim=False, timeout=15.0)
    assert isinstance(newest, C.Result) and newest.request_id == "r-000006"
    assert older is None
    assert len(_text_posts(daemon)) == 1, "a superseded prompt was posted"
    assert cl.latest_request_id(iid) == "r-000006"
    assert cl.run_points(iid, [(5, 5)], request_id="r-000005", claim=False) is None
    assert not [p for (m, p) in daemon.request_log if p.endswith("/points")]


def test_prompts_are_posted_in_the_order_they_were_claimed(cl, uploaded, daemon):
    """r-5 is checked and on its way when r-6 is claimed and its worker
    starts: r-6 waits for r-5's POST, so the daemon sees them in order and
    the newest prompt is the one that survives."""
    iid = uploaded.image_id
    daemon.gate.clear()     # keep jobs queued: supersession is decided by POST order
    real_post = cl._post_text
    in_flight = threading.Event()

    def slow_post(image_id, text, rid, *args, **kwargs):
        if rid == "r-000005":
            in_flight.set()
            time.sleep(0.5)
        return real_post(image_id, text, rid, *args, **kwargs)

    cl._post_text = slow_post
    out = {}

    def run(rid, text):
        try:
            out[rid] = cl.run_text(iid, text, request_id=rid, claim=False, timeout=15.0)
        except Exception as exc:  # pragma: no cover - reported below
            out[rid] = exc

    cl.claim_request_id(iid, "r-000005")
    a = threading.Thread(target=run, args=("r-000005", "dog"))
    a.start()
    assert in_flight.wait(5)
    cl.claim_request_id(iid, "r-000006")
    b = threading.Thread(target=run, args=("r-000006", "cat"))
    b.start()
    time.sleep(0.2)
    daemon.gate.set()
    a.join(20)
    b.join(20)
    posted = [daemon.jobs[j]["request_id"] for j in sorted(daemon.jobs)
              if daemon.jobs[j]["engine"] == "pcs"]
    assert posted == ["r-000005", "r-000006"], "POSTs left out of order"
    assert out["r-000005"] is None
    assert isinstance(out["r-000006"], C.Result), out


def test_claim_true_keeps_todays_behaviour(cl, uploaded):
    iid = uploaded.image_id
    cl.claim_request_id(iid, "r-000009")
    result = cl.run_text(iid, "cat", request_id="r-000003", timeout=15.0)
    assert isinstance(result, C.Result)
    assert cl.latest_request_id(iid) == "r-000003"


def test_claim_false_needs_a_request_id(cl, uploaded, daemon):
    with pytest.raises(ValueError):
        cl.run_text(uploaded.image_id, "cat", claim=False)
    with pytest.raises(ValueError):
        cl.run_points(uploaded.image_id, [(1, 1)], claim=False)
    assert _text_posts(daemon) == []


# =========================================================================== #
# an HTTP error from /hello is not "stale"
# =========================================================================== #
def test_a_daemon_of_another_major_that_refuses_hello_is_incompatible(sam3_home):
    """A daemon that enforces X-Sam3-Api on /hello too (as it did before the
    exemption) answers 400 version_mismatch.  That is step 4 -- incompatible
    -- not a stale file."""
    d = T.FakeDaemon(api_version="2.0", api_exempt=())
    try:
        with _pseudo_daemon() as proc:
            _write_runtime(d.runtime_info(pid=proc.pid))
            with pytest.raises(L.IncompatibleDaemon) as exc:
                L.find_or_spawn(spawn=False)
            assert "2.0" in str(exc.value)
            assert proc.poll() is None
    finally:
        d.close()


def test_an_api_error_from_a_live_daemon_of_ours_keeps_its_runtime_file(sam3_home):
    """A daemon of ours answering 503 (it is shutting down, say) is busy: its
    runtime.json stays, and it is waited for rather than replaced."""
    d = T.FakeDaemon()
    d.shutting_down = True
    try:
        with _pseudo_daemon() as proc:
            _write_runtime(d.runtime_info(pid=proc.pid))
            with pytest.raises(C.DaemonUnavailable) as exc:
                L.find_or_spawn(spawn=False)
            assert "did not answer" in str(exc.value)
            assert os.path.exists(L.runtime_file()), "a live daemon's runtime.json was deleted"
    finally:
        d.close()


# =========================================================================== #
# hostile or corrupt input
# =========================================================================== #
_GOOD_RUNTIME = {"port": 5, "token": "t" * 43, "pid": 1, "version": "v", "started_at": 1}


@pytest.mark.parametrize("raw", [
    json.dumps(_GOOD_RUNTIME).encode("utf-16"),
    b"\xff\xfe\x00garbage",
    b'{"port": 1e999, "token": "t", "pid": 1, "version": "v", "started_at": 1}',
    b'{"port": 5, "token": "t", "pid": Infinity, "version": "v", "started_at": 1}',
    b'{"port": 5, "token": "t", "pid": -Infinity, "version": "v", "started_at": 1}',
    b"[" * 200000 + b"]" * 200000,
    b'{"a": ' * 100000 + b"1" + b"}" * 100000,
    json.dumps(dict(_GOOD_RUNTIME, token="two\nlines")).encode("utf-8"),
], ids=["utf16", "not-utf8", "port-1e999", "pid-inf", "pid-minus-inf", "deep-list", "deep-dict",
        "token-two-lines"])
def test_a_corrupt_runtime_file_reads_as_stale(sam3_home, raw, monkeypatch):
    L.ensure_layout()
    Path(L.runtime_file()).write_bytes(raw)
    assert C.read_runtime_json(L.runtime_file()) is None
    with pytest.raises(C.DaemonUnavailable):
        L.find_or_spawn(spawn=False)
    spawns = []
    monkeypatch.setattr(L, "spawn_daemon", lambda argv, **k: spawns.append(argv) or 999999998)
    monkeypatch.setattr(L, "_wait_for_runtime", lambda *a, **k: False)
    with pytest.raises(L.DaemonStartTimeout):
        L.find_or_spawn(command=["/bin/true"], timeout=0.1)
    assert len(spawns) == 1, "a corrupt runtime.json must lead to a respawn"


_DEEP = b"[" * 200000 + b"]" * 200000


@pytest.mark.parametrize("respond", [
    lambda m, p, h: T.http_response(json.dumps(_hello_body(model_canvas={"width": 1})).encode()),
    lambda m, p, h: T.http_response(json.dumps(_hello_body()).replace(
        '"pid": 4242', '"pid": 1e999').encode()),
    lambda m, p, h: T.http_response(json.dumps(_hello_body()).replace(
        '"pid": 4242', '"pid": -Infinity').encode()),
    lambda m, p, h: T.http_response(_DEEP),
    lambda m, p, h: T.http_response(_DEEP, "500 Internal Server Error"),
    lambda m, p, h: T.http_response(b'{"error": ' * 50000 + b"1" + b"}" * 50000,
                                    "500 Internal Server Error"),
], ids=["canvas-without-height", "pid-1e999", "pid-minus-inf", "deep-200", "deep-500",
        "deep-error-envelope"])
def test_a_hostile_hello_is_a_typed_error(sam3_home, respond):
    srv = T.RawServer(respond)
    try:
        c = C.Sam3Client.from_runtime_info(srv.runtime_info(pid=1))
        with pytest.raises(C.Sam3ClientError):
            c.hello(check=False)
        c.close()
        with _pseudo_daemon() as proc:
            _write_runtime(srv.runtime_info(pid=proc.pid))
            with pytest.raises((C.Sam3ClientError, L.LauncherError)):
                L.find_or_spawn(spawn=False)
    finally:
        srv.close()


@pytest.mark.parametrize("fields", [
    {"progress": "abc"},
    {"progress": float("inf"), "queue_position": float("inf")},
    {"queue_position": float("nan")},
    {"queue_position": "x"},
    {"started_at": "yesterday"},
    {"created_at": [1]},
    {"elapsed_ms": {"ms": 1}},
])
def test_a_malformed_job_status_is_a_protocol_error(fields):
    payload = {"job_id": "j", "state": "running"}
    payload.update(fields)
    with pytest.raises(C.ProtocolError):
        C.JobStatus.from_dict(payload)


def _instance(**over):
    inst = {"instance_id": 0, "score": 0.5, "label": "x", "bbox": [0, 0, 4, 4],
            "mask_width": 4, "mask_height": 4, "blob_offset": 0, "blob_length": 16}
    inst.update(over)
    return inst


def _frame(header_over=None, instances=None, blob=b"\x80" * 16, raw_header=None):
    header = {"api_version": "1.1", "job_id": "j1", "request_id": "", "image_id": "img",
              "engine": "pcs", "state": "done", "prompt": {},
              "image": {"width": 64, "height": 48},
              "model_canvas": {"width": 64, "height": 48},
              "canvas_from_image": {"scale_x": 1.0, "scale_y": 1.0, "offset_x": 0.0,
                                    "offset_y": 0.0},
              "mask_encoding": "u8_soft", "elapsed_ms": 1.0, "truncated": False,
              "instances": [_instance()] if instances is None else instances}
    header.update(header_over or {})
    raw = raw_header if raw_header is not None else json.dumps(header).encode("utf-8")
    return b"SAM3RES\x00" + struct.pack("<I", len(raw)) + raw + blob


@pytest.mark.parametrize("frame", [
    _frame(instances=[_instance(bbox=[0, 0, float("inf"), 4])]),
    _frame({"image": {"width": float("inf"), "height": 48}}),
    _frame(instances=[_instance(mask_width=float("inf"))]),
    _frame(instances=[_instance(instance_id=float("inf"))]),
    _frame(instances=[_instance(blob_offset=float("-inf"))]),
    _frame({"blob_length": float("inf")}),
    _frame(raw_header=b"[" * 100000 + b"]" * 100000, blob=b""),
    _frame(raw_header=b'{"a": ' * 100000 + b"1" + b"}" * 100000, blob=b""),
    _frame({"prompt": "not an object"}),
    _frame({"prompt": [1, 2, 3]}),
    _frame({"elapsed_ms": {"ms": 1}}),
    _frame({"elapsed_ms": "soon"}),
    _frame({"elapsed_ms": 10 ** 400}),
    _frame(instances=[_instance(instance_id=-1)]),
    _frame(instances=[_instance(instance_id=2 ** 31)]),
    _frame(instances=[_instance(), _instance(blob_offset=16)], blob=b"\x80" * 32),
], ids=["bbox-inf", "image-width-inf", "mask-width-inf", "instance-id-inf",
        "blob-offset-minus-inf", "blob-length-inf", "deep-list-header", "deep-dict-header",
        "prompt-str", "prompt-list", "elapsed-dict", "elapsed-str", "elapsed-huge",
        "instance-id-negative", "instance-id-2-31", "instance-id-duplicate"])
def test_a_hostile_result_frame_is_a_protocol_error(frame):
    with pytest.raises(C.ProtocolError):
        C.parse_result_frame(frame)


def test_the_largest_legal_instance_id_is_accepted():
    result = C.parse_result_frame(_frame(instances=[_instance(instance_id=2 ** 31 - 1)]))
    assert result.instances[0].instance_id == 2 ** 31 - 1


def test_mutated_result_frames_are_decoded_or_refused_never_crash():
    """A seeded mutation fuzz of a valid three-instance frame: every outcome
    is a :class:`ProtocolError` or a frame that is internally consistent."""
    rng = random.Random(1234)
    w, h = 40, 30
    insts, blob, off = [], b"", 0
    for i, (x0, y0, x1, y1) in enumerate([(0, 0, 10, 10), (5, 5, 40, 30), (39, 29, 40, 30)]):
        n = (x1 - x0) * (y1 - y0)
        insts.append({"instance_id": i, "score": 0.9, "label": "l%d" % i, "bbox": [x0, y0, x1, y1],
                      "mask_width": x1 - x0, "mask_height": y1 - y0, "blob_offset": off,
                      "blob_length": n})
        blob += bytes(rng.randrange(256) for _ in range(n))
        off += n
    base_header = json.loads(_frame({"image": {"width": w, "height": h},
                                     "model_canvas": {"width": w, "height": h},
                                     "blob_length": len(blob)},
                                    instances=insts, blob=b"")[12:].decode("utf-8"))
    interesting = [-1, 0, 1, 255, 4096, 2 ** 31 - 1, 2 ** 31, 2 ** 63, 1e308, -1e308, 0.5,
                   float("inf"), float("-inf"), float("nan"), None, "7", "", [], {}, True]

    def mutate(obj):
        if isinstance(obj, dict) and obj:
            k = rng.choice(sorted(obj))
            r = rng.random()
            if r < 0.15:
                del obj[k]
            elif r < 0.6 or not isinstance(obj[k], (dict, list)):
                obj[k] = rng.choice(interesting)
            else:
                mutate(obj[k])
        elif isinstance(obj, list) and obj:
            i = rng.randrange(len(obj))
            r = rng.random()
            if r < 0.15:
                del obj[i]
            elif r < 0.5 or not isinstance(obj[i], (dict, list)):
                obj[i] = rng.choice(interesting)
            else:
                mutate(obj[i])

    accepted = 0
    for _ in range(3000):
        header = json.loads(json.dumps(base_header))
        for _ in range(rng.randint(1, 3)):
            mutate(header)
        raw = json.dumps(header).encode("utf-8")
        data = b"SAM3RES\x00" + struct.pack("<I", len(raw)) + raw + blob
        try:
            res = C.parse_result_frame(data)
        except C.ProtocolError:
            continue
        accepted += 1
        ids = [m.instance_id for m in res.instances]
        assert len(ids) == len(set(ids)) and all(0 <= i <= 2 ** 31 - 1 for i in ids)
        for m in res.instances:
            assert len(m.mask) == m.mask_width * m.mask_height == m.blob_length
            assert 0 <= m.bbox.x0 < m.bbox.x1 <= res.model_canvas.width
        assert isinstance(res.prompt, dict) and isinstance(res.elapsed_ms, float)
    assert accepted > 0


def test_an_image_accepted_with_an_infinite_size_is_a_protocol_error():
    with pytest.raises(C.ProtocolError):
        C.ImageAccepted.from_dict({"image_id": "i", "job_id": "j",
                                   "image": {"width": float("inf"), "height": 1},
                                   "model_canvas": {"width": 1, "height": 1},
                                   "canvas_from_image": {"scale_x": 1, "scale_y": 1}})


# =========================================================================== #
# one deadline per exchange; a long-poll is not a tight loop
# =========================================================================== #
def _drip(conn, gap=0.2):
    try:
        _read_head(conn)
        body = json.dumps({"api_version": C.API_VERSION, "pad": ""}).encode("utf-8")
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                     b"Content-Length: %d\r\n\r\n" % len(body))
        for i in range(len(body)):
            conn.sendall(body[i:i + 1])
            time.sleep(gap)
    except OSError:
        pass


def test_a_peer_that_drips_its_answer_is_bounded_by_the_timeout():
    """API.md §3.3 step 3: 3 s for the connect and the answer *together*.  A
    peer sending a byte just inside each recv timeout must not stretch it."""
    with _raw_listener(_drip) as (port, _accepted):
        c = C.Sam3Client("127.0.0.1", port, "t" * 43)
        start = time.monotonic()
        with pytest.raises(C.RequestTimeout):
            c.hello(timeout=1.0)
        elapsed = time.monotonic() - start
        c.close()
    assert elapsed < 2.5, "a 1 s exchange took %.1f s" % elapsed


def test_a_peer_that_drips_its_headers_is_bounded_by_the_timeout():
    """http.client reads those itself, with one recv after another."""
    def drip_headers(conn):
        try:
            _read_head(conn)
            conn.sendall(b"HTTP/1.1 200 OK\r\nX-Pad: ")
            for _ in range(100):
                conn.sendall(b"x")
                time.sleep(0.1)
        except OSError:
            pass

    with _raw_listener(drip_headers) as (port, _accepted):
        c = C.Sam3Client("127.0.0.1", port, "t" * 43)
        start = time.monotonic()
        with pytest.raises(C.RequestTimeout):
            c.hello(timeout=0.6)
        elapsed = time.monotonic() - start
        c.close()
    assert elapsed < 2.5, "a 0.6 s exchange took %.1f s" % elapsed


def test_a_launcher_probe_of_a_dripping_peer_keeps_its_budget(sam3_home):
    with _raw_listener(_drip) as (port, _accepted):
        with _pseudo_daemon() as proc:
            _write_runtime({"port": port, "token": "t" * 43, "pid": proc.pid, "version": "v",
                            "started_at": time.time(), "proof_key": "p" * 43})
            start = time.monotonic()
            with pytest.raises(C.DaemonUnavailable):
                L.find_or_spawn(spawn=False, read_timeout=1.0)
            elapsed = time.monotonic() - start
    assert elapsed < 3.0, "the /hello probe took %.1f s" % elapsed


@contextlib.contextmanager
def _frame_server(length, pieces):
    """A daemon that proves itself, then answers with a ``length``-byte frame:
    each of ``pieces`` is ``(bytes, pause after it)``."""
    def behave(conn):
        try:
            head = _read_head(conn).decode("latin-1")
            headers = {k.lower(): v.strip() for k, _, v in
                       (line.partition(":") for line in head.split("\r\n")[1:])}
            conn.sendall(T.proven_hello(headers).replace(b"Connection: close", b"X-Pad: 1"))
            _read_head(conn)
            conn.sendall(("HTTP/1.1 200 OK\r\nContent-Type: %s\r\nContent-Length: %d\r\n\r\n"
                          % (C.RESULT_CONTENT_TYPE, length)).encode("latin-1"))
            for data, pause in pieces:
                conn.sendall(data)
                time.sleep(pause)
        except OSError:
            pass

    with _raw_listener(behave) as (port, _accepted):
        c = C.Sam3Client("127.0.0.1", port, "t" * 43)
        try:
            yield c
        finally:
            c.close()


def test_a_large_frame_on_a_slow_link_outlasts_the_timeout():
    """The timeout is for the headers and for each wait; a frame whose bytes
    keep arriving is read to its end."""
    piece = b"\x00" * (32 * 1024)
    with _frame_server(8 * len(piece), [(piece, 0.15)] * 8) as c:
        start = time.monotonic()
        assert len(c.job_result_frame("j-1", timeout=0.6)) == 8 * len(piece)
        assert time.monotonic() - start > 0.6, "too fast to show anything"


@pytest.mark.parametrize("pieces", [
    [(b"\x00", 0.1)] * 100,                                # never fast enough
    [(b"\x00" * (1 << 20), 0.0), (b"", 10.0)],             # fast, then silent
], ids=["trickles", "stalls"])
def test_a_frame_that_stops_making_progress_is_given_up(pieces):
    with _frame_server(C.MAX_RESULT_FRAME_BYTES, pieces) as c:
        start = time.monotonic()
        with pytest.raises(C.RequestTimeout):
            c.job_result_frame("j-1", timeout=0.6)
        assert time.monotonic() - start < 4.0


def test_a_peer_that_ignores_wait_is_not_polled_in_a_tight_loop():
    status = json.dumps({"job_id": "j1", "state": "running", "engine": "pcs",
                         "progress": 0.5, "stage": "prompting"}).encode("utf-8")
    srv = T.RawServer(lambda m, p, h: T.http_response(status), proven=True)
    try:
        c = C.Sam3Client("127.0.0.1", srv.port, "t" * 43)
        start = time.monotonic()
        with pytest.raises(C.JobTimeout) as exc:
            c.wait_for_job("j1", stall_timeout=2.0)
        elapsed = time.monotonic() - start
        c.close()
        assert exc.value.stalled is True
        assert 1.5 < elapsed < 4.0
        assert len(srv.requests) <= 20, "%d polls in %.1f s" % (len(srv.requests), elapsed)
    finally:
        srv.close()


def test_a_long_poll_that_reports_progress_is_not_slowed_down(cl, uploaded):
    start = time.monotonic()
    result = cl.run_text(uploaded.image_id, "cat", timeout=15.0)
    assert isinstance(result, C.Result)
    assert time.monotonic() - start < 2.0


# =========================================================================== #
# the daemon's stdio has a file of its own
# =========================================================================== #
# The words are split so the spawn banner, which quotes the argv, cannot match.
_STDIO_CHILD = ("import sys; sys.stdout.write('stdout ' + 'of run %s\\n'); "
                "sys.stderr.write('Traceback (most recent ' + 'call last): run %s\\n')")


def _spawn_and_wait(tag):
    pid = L.spawn_daemon([sys.executable, "-c", _STDIO_CHILD % (tag, tag)])
    proc = L._spawned_proc(pid)
    if proc is not None:
        proc.wait(timeout=20)
    return pid


def test_the_daemons_stdio_goes_to_its_own_private_file(sam3_home):
    _spawn_and_wait("one")
    stdio = Path(L.stdio_log())
    assert stdio.parent == Path(L.log_dir())
    text = stdio.read_text(encoding="utf-8")
    assert "stdout of run one" in text and "Traceback (most recent call last): run one" in text
    server_text = Path(L.server_log()).read_text(encoding="utf-8")
    assert "stdout of run one" not in server_text, "stdio still shares the daemon's own log"
    assert "sam3gimpd spawn" in server_text
    if os.name != "nt":
        assert os.stat(str(stdio)).st_mode & 0o777 == 0o600


def test_the_previous_runs_stdio_is_kept(sam3_home):
    _spawn_and_wait("one")
    _spawn_and_wait("two")
    current = Path(L.stdio_log()).read_text(encoding="utf-8")
    previous = Path(L.stdio_log() + ".1").read_text(encoding="utf-8")
    assert "stdout of run two" in current and "run one" not in current
    assert "stdout of run one" in previous
    if os.name != "nt":
        assert os.stat(L.stdio_log() + ".1").st_mode & 0o777 == 0o600


def test_tail_log_includes_the_stdio_file(sam3_home):
    L.ensure_layout()
    Path(L.server_log()).write_text("logged line\n", encoding="utf-8")
    Path(L.stdio_log()).write_text("Traceback (most recent call last):\nBoom\n", encoding="utf-8")
    tail = L.tail_log()
    assert "logged line" in tail and "Boom" in tail
    assert L.tail_log(str(sam3_home / "nope.log")) == ""


def test_a_crash_at_start_still_reaches_the_timeout_error(sam3_home):
    with pytest.raises(L.DaemonStartTimeout) as exc:
        L.find_or_spawn(command=[sys.executable, "-c",
                                 "import sys; sys.stderr.write('ImportError: no torch\\n'); "
                                 "sys.exit(3)"], timeout=10.0)
    assert "ImportError: no torch" in exc.value.log_tail


# =========================================================================== #
# "the daemon we just started is outdated", decided by start time
# =========================================================================== #
def test_an_outdated_daemon_started_through_a_launcher_process_is_recognised(sam3_home,
                                                                             monkeypatch):
    """A uv venv's pythonw.exe is a launcher: the pid Popen reports is not the
    daemon's.  The daemon this call started is still recognised -- by when it
    started -- and the user is told to update instead of a second spawn."""
    monkeypatch.setattr(L, "RETIRE_WAIT_S", 0.3)
    d = T.FakeDaemon(prove_identity=False, api_version="1.0")
    spawns = []
    try:
        with _pseudo_daemon() as daemon_proc:
            def fake_spawn(argv, **kwargs):
                spawns.append(list(argv))
                _write_runtime(d.runtime_info(pid=daemon_proc.pid))
                return 999999998   # the launcher process, not the daemon

            monkeypatch.setattr(L, "spawn_daemon", fake_spawn)
            with pytest.raises(L.IncompatibleDaemon) as exc:
                L.find_or_spawn(command=["/bin/true"], timeout=5.0)
            assert "Update daemon" in str(exc.value)
            assert len(spawns) == 1, "the outdated daemon was started a second time"
    finally:
        d.close()


def test_an_outdated_daemon_that_was_already_starting_is_not_taken_for_ours(sam3_home,
                                                                           monkeypatch):
    """Our spawn found the lock taken and the holder -- an older daemon that
    started before we spawned -- published.  That is not the daemon this call
    started, so it is retired and the spawn is retried."""
    monkeypatch.setattr(L, "RETIRE_WAIT_S", 0.3)
    d = T.FakeDaemon(prove_identity=False, api_version="1.0")
    spawns = []
    try:
        with _pseudo_daemon() as old:
            def fake_spawn(argv, **kwargs):
                spawns.append(list(argv))
                info = d.runtime_info(pid=old.pid)
                info["started_at"] = time.time() - 600
                _write_runtime(info)
                return 999999998

            monkeypatch.setattr(L, "spawn_daemon", fake_spawn)
            with pytest.raises(L.DaemonStartTimeout):
                L.find_or_spawn(command=["/bin/true"], timeout=5.0)
            assert len(spawns) == 2, "an older daemon was mistaken for the one just started"
            assert d.shutting_down is True
    finally:
        d.close()


# =========================================================================== #
# placement rounds half up and clamps, like the daemon
# =========================================================================== #
def _place(bbox, uploaded, source, transform=(1.0, 1.0, 0.0, 0.0)):
    x0, y0, x1, y1 = bbox
    inst = C.MaskInstance(0, 1.0, "", C.BBox(x0, y0, x1, y1), x1 - x0, y1 - y0, 0,
                          (x1 - x0) * (y1 - y0))
    return C.place_instance(inst, C.CanvasTransform(*transform), C.Size(*uploaded),
                            C.Size(*source)).to_tuple()


def test_placement_rounds_halves_up_not_to_even():
    # uploaded 4x4 -> source 10x10 is a scale of 2.5: edges 2.5 and 7.5
    assert _place([1, 1, 3, 3], (4, 4), (10, 10)) == (3, 3, 5, 5)


def test_placement_is_clamped_into_the_source_image():
    # bbox a pixel past the uploaded image (§8.3 padding): clamped to the source
    assert _place([0, 0, 5, 5], (4, 4), (10, 10)) == (0, 0, 10, 10)
    assert _place([3, 3, 4, 4], (4, 4), (10, 10), transform=(1.0, 1.0, -2.0, -2.0)) == (9, 9, 1, 1)


def test_placement_matches_the_daemons_reference():
    masks = pytest.importorskip("sam3gimpd.masks")
    types = pytest.importorskip("sam3gimpd.types")
    rng = random.Random(7)
    for _ in range(2000):
        uw, uh = rng.randint(1, 60), rng.randint(1, 60)
        sw, sh = rng.randint(1, 300), rng.randint(1, 300)
        sx, sy = rng.choice([0.5, 1.0, 1.5, 2.0, 2.5, 1.25]), rng.choice([0.5, 1.0, 2.5, 3.0])
        ox, oy = rng.choice([0.0, 0.5, -1.0, 2.0]), rng.choice([0.0, 1.5, -0.5])
        x0, y0 = rng.randint(0, 80), rng.randint(0, 80)
        x1, y1 = x0 + rng.randint(1, 40), y0 + rng.randint(1, 40)
        ours = _place([x0, y0, x1, y1], (uw, uh), (sw, sh), (sx, sy, ox, oy))
        theirs = masks.source_rect_for_bbox(
            types.BBox(x0, y0, x1, y1), types.CanvasTransform(sx, sy, ox, oy),
            (uw, uh), (sw, sh))
        assert ours == tuple(theirs), ([x0, y0, x1, y1], (uw, uh), (sw, sh), (sx, sy, ox, oy))
