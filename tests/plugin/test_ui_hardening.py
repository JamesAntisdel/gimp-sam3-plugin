"""Canvas, main dialog and Setup dialog hardening tests.

They drive the real widgets (GTK 3 and a display; skipped without them) with
the daemon, the launcher and the slow parts of ``bootstrap`` replaced by fakes.
"""

from __future__ import annotations

import math
import os
import threading
import time
import types

import pytest

from ui import canvas as cv

pytestmark = pytest.mark.needs_gtk


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def _gtk():
    import gi
    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk, GLib, Gtk
    return Gtk, Gdk, GLib


def _pump(seconds):
    Gtk, _Gdk, _GLib = _gtk()
    deadline = time.time() + seconds
    while time.time() < deadline:
        while Gtk.events_pending():
            Gtk.main_iteration_do(False)
        time.sleep(0.01)


def _wait(predicate, seconds=8.0):
    deadline = time.time() + seconds
    while time.time() < deadline:
        _pump(0.03)
        if predicate():
            return True
    return False


def _render(canvas, width=820, height=640):
    import cairo
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    canvas.do_draw(cairo.Context(surface))
    surface.flush()
    return surface


def _allocate(canvas, width=820, height=640):
    _Gtk, Gdk, _GLib = _gtk()
    canvas.show()
    alloc = Gdk.Rectangle()
    alloc.x = alloc.y = 0
    alloc.width, alloc.height = width, height
    canvas.size_allocate(alloc)


def _click(canvas, x, y, button=1):
    _Gtk, Gdk, _GLib = _gtk()
    for kind, handler in ((Gdk.EventType.BUTTON_PRESS, canvas.do_button_press_event),
                          (Gdk.EventType.BUTTON_RELEASE, canvas.do_button_release_event)):
        ev = Gdk.Event.new(kind)
        ev.button = button
        ev.x, ev.y = float(x), float(y)
        ev.state = 0
        handler(ev)


# --------------------------------------------------------------------------- #
# the marching-ants outline must not freeze the GTK thread
# --------------------------------------------------------------------------- #
SIDE = 1008
IN, OUT = b"\xdc", b"\x14"      # a soft mask whose edge crosses 128, as the daemon sends


def _disc_mask():
    rows = []
    r2 = 450.0 ** 2
    for y in range(SIDE):
        dy = y - 504.0
        if dy * dy >= r2:
            rows.append(OUT * SIDE)
            continue
        half = math.sqrt(r2 - dy * dy)
        x0 = int(math.floor(504.0 - half)) + 1
        x1 = int(math.ceil(504.0 + half))
        rows.append(OUT * x0 + IN * (x1 - x0) + OUT * (SIDE - x1))
    return b"".join(rows)


def _blinds_mask():
    """Horizontal slats on a 12 px pitch, joined by one upright at the side."""
    slat = OUT * 51 + IN * 899 + OUT * 58
    gap = OUT * 51 + IN * 9 + OUT * (SIDE - 60)
    return b"".join(slat if y % 12 < 7 else gap for y in range(SIDE))


def _comb_mask(pitch):
    """Teeth ``pitch`` px apart hanging from an 8 px spine: a railing, a fence."""
    tooth = pitch // 2
    row = (IN * tooth + OUT * (pitch - tooth)) * (SIDE // pitch)
    return b"".join(IN * SIDE if y < 8 else row for y in range(SIDE))


MASKS = {
    "disc": _disc_mask,
    "blinds": _blinds_mask,
    "comb-8px": lambda: _comb_mask(8),
    "comb-2px": lambda: _comb_mask(2),
}


def _full_canvas_widget(mask):
    canvas = cv.Sam3Canvas()
    canvas.set_image(bytes(SIDE * SIDE * 3), SIDE, SIDE)
    _allocate(canvas)
    header = {
        "request_id": "r-1",
        "model_canvas": {"width": SIDE, "height": SIDE},
        "canvas_from_image": {"scale_x": 1.0, "scale_y": 1.0, "offset_x": 0.0, "offset_y": 0.0},
        "instances": [{"instance_id": 0, "score": 0.9, "label": "x", "bbox": [0, 0, SIDE, SIDE],
                       "mask_width": SIDE, "mask_height": SIDE}],
    }
    canvas.set_result_frame(cv.encode_frame(header, [mask]))
    return canvas


def _longest_gtk_block_of_a_threshold_step(canvas, threshold):
    """The longest single stretch the GTK thread is held by one threshold
    step: the step and its redraw, whatever it defers to the main loop, and
    the redraw that finally shows the outline at the new threshold."""
    Gtk, _Gdk, _GLib = _gtk()
    active = canvas.active_instance_id
    blocks = []

    def traced():
        cached = canvas._contour_cache.get(active)
        return cached is not None and cached[0] == threshold

    start = time.perf_counter()
    canvas.set_mask_threshold(threshold)
    _render(canvas)
    blocks.append(time.perf_counter() - start)
    deadline = time.monotonic() + 5.0
    while not traced() and time.monotonic() < deadline:
        if Gtk.events_pending():
            start = time.perf_counter()
            Gtk.main_iteration_do(False)
            blocks.append(time.perf_counter() - start)
        else:
            time.sleep(0.005)
    assert traced(), "the outline at threshold %d was never traced" % threshold
    start = time.perf_counter()
    _render(canvas)
    blocks.append(time.perf_counter() - start)
    return max(blocks)


@pytest.mark.parametrize("name", list(MASKS))
def test_a_threshold_step_never_holds_the_gtk_thread_for_long(name):
    """Measured per threshold step on a 1008x1008 instance: disc 0.04 s,
    blinds 2.3 s, 8 px comb 5.8 s, 2 px comb ~100 s -- the whole window
    frozen while the outline of one comb-like mask was traced and simplified."""
    if not cv.GTK_AVAILABLE:
        pytest.skip("GTK is unavailable")
    canvas = _full_canvas_widget(MASKS[name]())
    try:
        longest = _longest_gtk_block_of_a_threshold_step(canvas, 131)
        assert longest < 0.5, "%s: the GTK thread was held %.2f s" % (name, longest)
    finally:
        canvas.destroy()


def test_tracing_is_bounded_by_the_point_budget():
    """One 2 px comb is a single contour of about a million points; the cap must
    apply while a contour is traced, not after."""
    binary = cv.binarize(_comb_mask(2), 128)
    start = time.perf_counter()
    contours = cv.trace_contours(binary, SIDE, SIDE)
    elapsed = time.perf_counter() - start
    assert sum(map(len, contours)) <= 20000
    assert elapsed < 0.5, "tracing took %.2f s" % elapsed


def test_an_ordinary_outline_is_unchanged():
    """The bounds only bite on pathological masks: an ordinary object's
    outline is exactly what unbounded tracing and simplification give."""
    mask = _disc_mask()
    binary = cv.binarize(mask, 128)
    reference = []
    for contour in cv.trace_contours(binary, SIDE, SIDE, max_contours=10 ** 6,
                                     max_points=10 ** 9):
        pts = cv.simplify_polyline([(x + 0.5, y + 0.5) for (x, y) in contour], 0.75)
        if len(pts) >= 3:
            reference.append(pts)
    assert cv.contour_polygons(mask, SIDE, SIDE, 128) == reference


# --------------------------------------------------------------------------- #
# a click includes as well as excludes
# --------------------------------------------------------------------------- #
def _one_disc_canvas():
    canvas = cv.Sam3Canvas()
    canvas.set_image(bytes(320 * 240 * 3), 320, 240)
    _allocate(canvas, 640, 480)
    header = {
        "request_id": "r-1",
        "model_canvas": {"width": 320, "height": 240},
        "canvas_from_image": {"scale_x": 1.0, "scale_y": 1.0, "offset_x": 0.0, "offset_y": 0.0},
        "instances": [{"instance_id": 0, "score": 0.9, "label": "x", "bbox": [100, 80, 140, 120],
                       "mask_width": 40, "mask_height": 40}],
    }
    canvas.set_result_frame(cv.encode_frame(header, [b"\xff" * 1600]))
    canvas.set_interaction_mode("select")
    return canvas


@pytest.mark.parametrize("button", [1, 3])
def test_clicking_an_unticked_instance_ticks_it_again(button):
    if not cv.GTK_AVAILABLE:
        pytest.skip("GTK is unavailable")
    canvas = _one_disc_canvas()
    try:
        seen = []
        canvas.connect("instance-visibility-changed", lambda _w, i, v: seen.append((i, v)))
        wx, wy = canvas.canvas_to_widget_point(120.0, 100.0)
        _click(canvas, wx, wy, button)
        assert canvas.get_instance(0).visible is False
        _click(canvas, wx, wy, button)
        assert canvas.get_instance(0).visible is True, "a click could only untick"
        assert seen == [(0, False), (0, True)]
    finally:
        canvas.destroy()


# --------------------------------------------------------------------------- #
# a hostile label cannot break drawing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("label", ["a\x00b", "a\ud800b", "tab\there", "L" * 5000],
                         ids=["nul", "surrogate", "control", "long"])
def test_a_hostile_label_is_cleaned_and_drawn(label):
    if not cv.GTK_AVAILABLE:
        pytest.skip("GTK is unavailable")
    canvas = _one_disc_canvas()
    try:
        header = {
            "request_id": "r-2",
            "model_canvas": {"width": 320, "height": 240},
            "canvas_from_image": {"scale_x": 1.0, "scale_y": 1.0,
                                  "offset_x": 0.0, "offset_y": 0.0},
            "instances": [{"instance_id": 0, "score": 0.9, "label": label,
                           "bbox": [100, 80, 140, 120], "mask_width": 40, "mask_height": 40}],
        }
        canvas.set_result_frame(cv.encode_frame(header, [b"\xff" * 1600]))
        shown = canvas.get_instance(0).label
        shown.encode("utf-8")                         # no lone surrogate left
        assert "\x00" not in shown and all(ch.isprintable() for ch in shown), repr(shown)
        assert 0 < len(shown) <= 200
        canvas._hover_id = 0
        _render(canvas)                               # the hover badge draws the label
        # And the badge itself survives a label that got past the cleaning.
        canvas.get_instance(0).label = label
        _render(canvas)
    finally:
        canvas.destroy()


# --------------------------------------------------------------------------- #
# the main dialog, against a fake daemon
# --------------------------------------------------------------------------- #
class _Hello:
    api_version = "1.0"
    engine_mode = "stub"
    capabilities = ["pcs", "pvs", "exemplar_boxes"]

    def has_capability(self, name):
        return name in self.capabilities

    def __getattr__(self, name):
        return ""


class _Accepted:
    def __init__(self, image_id):
        self.image_id = image_id


def _frame(request_id, image_id, label="x"):
    import client as C
    header = {
        "api_version": "1.0", "job_id": "j-" + request_id, "request_id": request_id,
        "image_id": image_id, "engine": "pcs", "state": "done",
        "prompt": {"kind": "text", "text": "x"},
        "image": {"width": 8, "height": 8},
        "model_canvas": {"width": 8, "height": 8},
        "canvas_from_image": {"scale_x": 1.0, "scale_y": 1.0, "offset_x": 0.0, "offset_y": 0.0},
        "mask_encoding": "u8_soft", "elapsed_ms": 1.0, "truncated": False,
        "instances": [
            {"instance_id": 0, "score": 0.9, "label": label, "bbox": [0, 0, 4, 4],
             "mask_width": 4, "mask_height": 4, "blob_offset": 0, "blob_length": 16},
        ],
    }
    return C.parse_result_frame(cv.encode_frame(header, [b"\xff" * 16]))


def _on_gtk_thread():
    return threading.current_thread() is threading.main_thread()


class _FakeClient:
    """A daemon that answers every prompt with a one-instance frame.  It has
    the request-id API the client is gaining: ``claim_request_id`` and the
    ``claim`` keyword of ``run_text`` / ``run_points``."""

    def __init__(self, C, log):
        self._C = C
        self.log = log
        self.alive = True
        self.label = "x"
        self.gates = {}            # "text:<phrase>" / "points" -> Event the prompt waits on
        self.progress = None       # callable(on_progress) run inside a prompt
        self.hello_gate = None     # Event GET /hello waits on before answering
        self.claims = []           # (image_id, request_id, on the GTK thread)
        self.runs = []             # (kind, image_id, request_id, claim kwarg)
        self.order = []

    def _check(self, what):
        self.log.append(what)
        if not self.alive:
            raise self._C.DaemonUnavailable(
                "connection refused at http://127.0.0.1:1 -- the daemon is not listening")

    def claim_request_id(self, image_id, request_id):
        self.claims.append((image_id, request_id, _on_gtk_thread()))
        self.order.append("claim:%s" % request_id)

    def hello(self, check=True, timeout=None):
        if self.hello_gate is not None:
            self.hello_gate.wait(5.0)
        self._check("hello")
        return _Hello()

    def upload_image(self, pixels, width, height, **kw):
        self._check("upload")
        return _Accepted("img-%d" % id(self))

    def _prompt(self, kind, image_id, request_id, claim, on_progress, gate_key):
        self.order.append("run:%s" % request_id)
        self.runs.append((kind, image_id, request_id, claim))
        gate = self.gates.pop(gate_key, None)
        if gate is not None:
            gate.wait(5.0)
        if not self.alive:
            time.sleep(0.3)
        self._check(gate_key)
        if self.progress is not None:
            self.progress(on_progress)
        return _frame(request_id, image_id, self.label)

    def run_text(self, image_id, text, *, request_id=None, claim=True, on_progress=None, **kw):
        return self._prompt("text", image_id, request_id, claim, on_progress, "text:" + text)

    def run_points(self, image_id, points=None, *, box=None, request_id=None, claim=True,
                   on_progress=None, **kw):
        return self._prompt("points", image_id, request_id, claim, on_progress, "points")

    def delete_image(self, image_id):
        self.log.append("delete")

    def close(self):
        self.log.append("close")


def _uploaded():
    geometry = types.SimpleNamespace(width=8, height=8, source_width=8, source_height=8)
    return types.SimpleNamespace(pixels=bytes(8 * 8 * 3), geometry=geometry)


@pytest.fixture
def dialog(sam3_home, monkeypatch):
    import gi
    gi.require_version("Gtk", "3.0")
    import client as C
    import ui.main_dialog as md
    log, clients, events = [], [], []

    def fake_find_or_spawn(**kw):
        events.append(kw.get("on_event"))
        client = _FakeClient(C, log)
        clients.append(client)
        return types.SimpleNamespace(client=client, hello=_Hello(), info={"pid": 1, "port": 1},
                                     spawned=True, close=client.close)

    monkeypatch.setattr(md.launcher_mod, "find_or_spawn", fake_find_or_spawn)
    monkeypatch.setattr(md.MainDialog, "_read_pixels", lambda self: _uploaded())
    dlg = md.MainDialog(None, stub=True)
    dlg.show_all()
    assert _wait(lambda: dlg._accepted is not None, 5.0), "the first session never came up"
    ns = types.SimpleNamespace(md=md, C=C, dlg=dlg, clients=clients, log=log, events=events)
    yield ns
    dlg._release()
    dlg.destroy()
    _pump(0.05)


def _status(dlg):
    return dlg._status.get_text()


# -- the request id is claimed on the GTK thread ---------------------------- #
def test_prompts_claim_their_request_id_on_the_gtk_thread(dialog):
    dlg, client = dialog.dlg, dialog.clients[0]
    image_id = dlg._accepted.image_id
    dlg._prompt_entry.set_text("apple")
    dlg._segment_text()
    # Claimed before _segment_text returned, i.e. on the GTK thread and in
    # the order the user issued the prompts -- not by whichever worker
    # thread happens to reach the client last.
    assert client.claims == [(image_id, dlg._latest_request_id, True)], client.claims
    assert _wait(lambda: "instance(s)" in _status(dlg)), _status(dlg)
    assert client.runs == [("text", image_id, dlg._latest_request_id, False)], client.runs
    assert client.order == ["claim:" + dlg._latest_request_id, "run:" + dlg._latest_request_id]

    dlg._mode_points.set_active(True)
    dlg._canvas.add_point(2.0, 2.0, 1)
    rid = dlg._latest_request_id
    assert client.claims[-1] == (image_id, rid, True)
    assert _wait(lambda: len(client.runs) == 2)
    assert client.runs[-1] == ("points", image_id, rid, False)


# -- a queued progress update must not overwrite the finished bar ----------- #
def test_a_late_progress_update_does_not_overwrite_the_finished_state(dialog):
    dlg, client = dialog.dlg, dialog.clients[0]
    status = types.SimpleNamespace

    def report(on_progress):
        on_progress(status(progress=0.4, stage="encoding", state="running"))
        on_progress(status(progress=0.9, stage="decoding", state="running"))

    client.progress = report
    dlg._prompt_entry.set_text("car")
    dlg._segment_text()
    # Hold the GTK loop, as a redraw or a GIMP call does, so the progress
    # callbacks and the result are all queued before it runs again.
    time.sleep(0.4)
    assert _wait(lambda: "instance(s)" in _status(dlg)), _status(dlg)
    _pump(0.3)
    assert "decoding" not in dlg._progress.get_text(), dlg._progress.get_text()
    assert dlg._progress.get_fraction() == 0.0


# -- a hostile label reaches the list sanitised ----------------------------- #
@pytest.mark.parametrize("label", ["a\ud800b", "a\x00b", "L" * 300000],
                         ids=["surrogate", "nul", "long"])
def test_a_hostile_label_does_not_wedge_the_dialog(dialog, label):
    dlg, client = dialog.dlg, dialog.clients[0]
    client.label = label
    dlg._prompt_entry.set_text("new")
    dlg._segment_text()
    assert _wait(lambda: "instance(s)" in _status(dlg), 5.0), _status(dlg)
    rows = [row[1] for row in dlg._store]
    assert len(rows) == 1
    shown = rows[0]
    assert "b" in shown or label.startswith("L"), "the row was truncated: %r" % shown
    assert len(shown) <= 200
    dlg._canvas._hover_id = 0
    _render(dlg._canvas, 300, 200)


# -- a failing keepalive keeps the replay of a newer prompt ----------------- #
def test_a_prompt_issued_during_a_failing_keepalive_reaches_the_new_daemon(dialog):
    dlg, clients = dialog.dlg, dialog.clients
    first = clients[0]
    gate = threading.Event()
    first.hello_gate = gate
    first.alive = False                       # the daemon idled out
    assert dlg._keepalive() is True           # GET /hello is on the wire...
    _pump(0.05)
    dlg._prompt_entry.set_text("guitar")
    dlg._segment_text()                       # ...when the user presses Segment
    _pump(0.05)
    gate.set()
    assert _wait(lambda: len(clients) == 2 and "instance(s)" in _status(dlg), 8.0), (
        _status(dlg), dialog.log)
    assert [run[0] for run in clients[1].runs] == ["text"], "the prompt never reached the new daemon"


# -- Clear points supersedes the running point job -------------------------- #
@pytest.mark.parametrize("how", ["button", "escape"])
def test_clear_points_drops_the_running_point_job(dialog, how):
    dlg, client = dialog.dlg, dialog.clients[0]
    gate = threading.Event()
    client.gates["points"] = gate
    dlg._mode_points.set_active(True)
    dlg._canvas.add_point(2.0, 2.0, 1)
    assert _wait(lambda: client.runs, 2.0)
    if how == "button":
        dlg._clear_points()                    # the Clear points button
    else:
        dlg._canvas.clear_points()             # Esc on the canvas
    gate.set()
    _pump(0.5)
    assert dlg._result is None and dlg._instances == [], "the cleared job's result was adopted"
    assert dlg._canvas.points == []
    assert not dlg._canvas._busy, "the busy bar outlived the job"


# -- Apply names outputs after the prompt that made the result -------------- #
def test_apply_names_outputs_after_the_prompt_of_the_result(dialog):
    dlg = dialog.dlg
    dlg._prompt_entry.set_text("apple")
    dlg._segment_text()
    assert _wait(lambda: dlg._result is not None)
    dlg._prompt_entry.set_text("pear")       # typed, not segmented
    assert dlg.output_options().group_name == "apple"
    assert dlg._mask_result().prompt_text == "apple"


# -- late launcher events after close are dropped --------------------------- #
def test_a_launcher_event_after_close_does_not_touch_the_window(dialog):
    dlg = dialog.dlg
    on_event = dialog.events[0]
    assert callable(on_event)
    dlg._release()                            # Close
    before = _status(dlg)
    # The handshake thread can keep reporting for a minute after Close.
    threading.Thread(target=lambda: on_event("handshake", "still waiting")).start()
    _pump(0.3)
    assert _status(dlg) == before, "a late launcher event was written into a closed dialog"


# -- no reconnect while the cancelled install is still stopping ------------- #
def test_setup_closing_waits_for_its_worker_before_reconnecting(dialog, monkeypatch):
    import ui.setup_dialog as sd
    md, dlg = dialog.md, dialog.dlg
    monkeypatch.setenv("SAM3_FORCE_DEVICE", "cpu")
    assert md._optional("ui.setup_dialog") is sd
    stopping = threading.Event()
    opened = []

    def run(self):
        opened.append(self)
        # A cancelled install whose child is slow to die: the worker thread
        # outlives the window.
        self._worker.start(lambda: stopping.wait(10.0), lambda *_a: None)
        return int(sd.Gtk.ResponseType.CLOSE)

    monkeypatch.setattr(sd.SetupDialog, "run", run)
    spawns = []
    orig = md.launcher_mod.find_or_spawn

    def spawn(**kw):
        thread = opened[-1]._worker._thread if opened else None
        spawns.append(bool(thread is not None and thread.is_alive()))
        return orig(**kw)

    monkeypatch.setattr(md.launcher_mod, "find_or_spawn", spawn)
    dlg._client = None                         # the session is down: Setup was opened to fix it
    dlg._open_setup("install")
    _pump(0.6)
    assert spawns == [], "a daemon was spawned while the install was still stopping"
    stopping.set()
    assert _wait(lambda: spawns, 5.0), "no reconnect after the install stopped"
    assert spawns == [False]
    assert _wait(lambda: dlg._client is not None, 5.0)


# --------------------------------------------------------------------------- #
# the Setup dialog
# --------------------------------------------------------------------------- #
def _sd():
    import gi
    gi.require_version("Gtk", "3.0")
    import ui.setup_dialog as sd
    return sd


def _wait_idle(dlg, seconds=5.0):
    deadline = time.time() + seconds
    while time.time() < deadline and dlg._worker.busy:
        _pump(0.05)
    _pump(0.05)


# -- the install log keeps following its output ----------------------------- #
@pytest.fixture
def animations():
    Gtk, _Gdk, _GLib = _gtk()
    settings = Gtk.Settings.get_default()
    old = settings.get_property("gtk-enable-animations")
    settings.set_property("gtk-enable-animations", True)
    yield
    settings.set_property("gtk-enable-animations", old)


def _log_window(sd):
    Gtk, _Gdk, _GLib = _gtk()
    win = Gtk.Window()
    win.set_default_size(700, 300)
    log = sd.LogView(height=130)
    win.add(log)
    win.show_all()
    return win, log


def _at_end(log):
    adj = log.get_vadjustment()
    return adj.get_value() + adj.get_page_size() >= adj.get_upper() - 24.0


def _feed(log, count, interval_ms):
    """Append ``count`` lines from a GLib timer, as the install's idle
    callbacks do, and record whether the view ever stopped following."""
    _Gtk, _Gdk, GLib = _gtk()
    state = {"n": 0, "lost": None}

    def tick():
        log.append("       line %d: Resolved 61 packages in 1.2s" % state["n"])
        state["n"] += 1
        if state["lost"] is None and not log._pinned:
            state["lost"] = state["n"]
        return state["n"] < count

    GLib.timeout_add(interval_ms, tick)
    assert _wait(lambda: state["n"] >= count, count * interval_ms / 1000.0 + 10.0)
    _pump(0.8)                                 # let the last scroll animation finish
    return state["lost"]


def test_the_install_log_keeps_following_with_animations_on(animations):
    sd = _sd()
    win, log = _log_window(sd)
    try:
        _pump(0.3)
        lost = _feed(log, 150, 30)
        assert lost is None, "the log stopped following after line %d" % lost
        assert log._pinned and _at_end(log), "the newest line is not in view"
    finally:
        win.destroy()


def test_the_install_log_keeps_following_across_the_line_cap(animations):
    sd = _sd()
    win, log = _log_window(sd)
    try:
        for i in range(sd._MAX_LOG_LINES - 5):
            log.append("prefill %d" % i)
        _pump(0.6)
        log.get_vadjustment().set_value(log.get_vadjustment().get_upper())
        _pump(0.6)
        assert log._pinned
        lost = _feed(log, 15, 150)
        assert lost is None, "the log stopped following at the line cap (line %d)" % lost
        assert _at_end(log)
    finally:
        win.destroy()


def test_scrolling_up_stops_following_and_the_end_resumes_it(animations):
    _Gtk, Gdk, _GLib = _gtk()
    sd = _sd()
    win, log = _log_window(sd)
    try:
        for i in range(200):
            log.append("line %d" % i)
        _pump(0.8)
        assert log._pinned and _at_end(log)
        adj = log.get_vadjustment()
        # The user turns the wheel up over the log...
        event = Gdk.Event.new(Gdk.EventType.SCROLL)
        event.direction = Gdk.ScrollDirection.UP
        log._view.emit("scroll-event", event)
        adj.set_value(0.0)
        _pump(0.2)
        assert not log._pinned
        for i in range(20):
            log.append("more %d" % i)
        _pump(0.8)
        assert adj.get_value() == 0.0, "the view was dragged away from what the user reads"
        # ...and back down to the end: following resumes.
        adj.set_value(adj.get_upper() - adj.get_page_size())
        _pump(0.2)
        assert log._pinned
        log.append("tail")
        _pump(0.8)
        assert _at_end(log)
        # Dragging the scrollbar away from the end stops following too.
        Gtk, _Gdk, _GLib = _gtk()
        log.get_vscrollbar().emit("change-value", Gtk.ScrollType.JUMP, 0.0)
        adj.set_value(0.0)                     # ...where the drag puts the view
        _pump(0.2)
        assert not log._pinned and adj.get_value() == 0.0
        log.append("more")
        _pump(0.8)
        assert adj.get_value() == 0.0
    finally:
        win.destroy()


# -- opening Setup does not run nvidia-smi on the GTK thread ---------------- #
@pytest.mark.skipif(os.name == "nt", reason="a POSIX shell script stands in for nvidia-smi")
def test_opening_setup_does_not_wait_for_nvidia_smi(sam3_home, monkeypatch, tmp_path):
    sd = _sd()
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    smi = fakebin / "nvidia-smi"
    smi.write_text('#!/bin/sh\nsleep 1.5\ncase "$1" in\n  -L) echo "GPU 0: Fake RTX (UUID: GPU-0)";;\n'
                   '  *) echo "576.02";;\nesac\n')
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", "%s%s%s" % (fakebin, os.pathsep, os.environ.get("PATH", "")))
    for name in ("SAM3_FORCE_DEVICE", "SAM3_ASSUME_NVIDIA", "SAM3_ASSUME_ROCM"):
        monkeypatch.delenv(name, raising=False)
    start = time.perf_counter()
    dlg = sd.SetupDialog()
    held = time.perf_counter() - start
    try:
        assert held < 1.0, "SetupDialog() held the GTK thread %.1f s" % held
        assert "Checking" in dlg._env_summary.get_text()
        assert _wait(lambda: dlg._report is not None and not dlg._worker.busy, 10.0)
        assert dlg._report.accelerator.kind == "cuda"
        assert "Checking" not in dlg._env_summary.get_text()
        start = time.perf_counter()
        dlg.refresh()
        assert time.perf_counter() - start < 0.5, "detection is not remembered"
    finally:
        _wait_idle(dlg, 10.0)
        dlg.destroy()


# -- the HF token ----------------------------------------------------------- #
def _weights_ready(sd, monkeypatch, tmp_path):
    import launcher as L
    bs = sd.bootstrap
    monkeypatch.setenv("SAM3_FORCE_DEVICE", "cpu")
    py = tmp_path / "python"
    py.write_text("")
    L.set_configured_python(str(py), has_daemon=True)
    monkeypatch.setattr(bs, "probe_interpreter", lambda p, **k: dict(
        ok=True, python_version="3.12.10", torch="2.10.0", torchvision="0.25.0", cuda=False,
        transformers="5.16.1",
        sam3gimpd="0.1.1", path=p))
    checked = []

    def validate(token, **kw):
        checked.append(token)
        time.sleep(0.2)
        return {"ok": True, "message": "Token accepted."}

    monkeypatch.setattr(bs, "validate_hf_token", validate)
    monkeypatch.setattr(bs, "check_gated_access", lambda t, **k: {"ok": True, "message": "ok"})
    ran = []

    class Installer:
        def __init__(self, plan, **kw):
            self.kw = kw

        def run(self):
            ran.append(dict(self.kw.get("env") or {}))
            return bs.InstallOutcome(ok=True)

    monkeypatch.setattr(bs, "Installer", Installer)
    monkeypatch.setattr(sd.SetupDialog, "_show_error", lambda self, t, m: None)
    return ran


def test_an_edited_token_is_not_the_checked_token(sam3_home, monkeypatch, tmp_path):
    sd = _sd()
    _weights_ready(sd, monkeypatch, tmp_path)
    dlg = sd.SetupDialog(page="weights")
    try:
        _wait_idle(dlg)
        entry = dlg._token_entry
        entry.set_text("hf_" + "A" * 30)
        dlg._on_check_token()
        _wait_idle(dlg)
        assert dlg._download_button.get_sensitive()
        entry.set_text("hf_" + "B" * 30)        # edited after the check
        assert not dlg._download_button.get_sensitive(), "an unchecked token can be downloaded with"
        assert not dlg._token_ok
        # Edited while the check is running: the verdict is about the old text.
        dlg._on_check_token()
        _pump(0.05)
        entry.set_text("hf_" + "C" * 30)
        _wait_idle(dlg)
        assert not dlg._download_button.get_sensitive()
    finally:
        dlg.destroy()


def test_the_token_is_cleared_after_the_download_and_on_close(sam3_home, monkeypatch, tmp_path):
    sd = _sd()
    ran = _weights_ready(sd, monkeypatch, tmp_path)
    dlg = sd.SetupDialog(page="weights")
    try:
        _wait_idle(dlg)
        token = "hf_" + "A" * 30
        dlg._token_entry.set_text(token)
        dlg._on_check_token()
        _wait_idle(dlg)
        dlg._download_button.clicked()
        _wait_idle(dlg)
        assert ran and ran[0].get("HF_TOKEN") == token
        assert "weights downloaded" in dlg._status.get_text()
        assert dlg._token_entry.get_text() == "", "the token stayed in the entry"
        assert not dlg._download_button.get_sensitive()
        dlg._token_entry.set_text(token)
        buffer = dlg._token_entry.get_buffer()
    finally:
        dlg.destroy()
    assert buffer.get_text() == "", "the token outlived the dialog"


# -- an emptied idle box is not "never exit" -------------------------------- #
def test_an_emptied_idle_box_keeps_the_saved_timeout(sam3_home):
    import launcher as L
    sd = _sd()
    dlg = sd.SetupDialog()
    try:
        spin = dlg._idle_spin
        spin.set_value(10)
        assert L.configured_idle_ttl() == 600.0
        spin.set_text("")
        spin.update()                          # what focus-out and Enter do
        assert L.configured_idle_ttl() == 600.0, "an empty box was saved as 'never exit'"
        assert spin.get_value() == 10.0
        spin.set_text("0")
        spin.update()                          # a typed 0 still means never
        assert L.configured_idle_ttl() == 0.0
    finally:
        dlg.destroy()


# -- *.localhost is not this machine ---------------------------------------- #
@pytest.mark.parametrize("url,off", [
    ("http://foo.localhost:8765", True),
    ("http://localhost.:8765", True),
    ("http://localhost:8765", False),
    ("http://LOCALHOST:8765", False),
    ("http://127.0.0.2:8765", False),
])
def test_only_literal_loopback_is_on_this_machine(url, off):
    assert _sd().remote_is_off_machine(url) is off


# -- Doctor renders whatever it is given ------------------------------------ #
@pytest.mark.parametrize("payload", [
    {"local": {"summary": "x"}, "daemon": ["not", "a", "dict"]},
    {"local": {"summary": "x"}, "daemon": {"models_loaded": [1, 2], "memory": 5}},
    {"local": "nope", "daemon": None, "crash_log": "one string", "doctor_argv": 7},
    {"local": {"paths": ["a"], "completed": [1, None]},
     "daemon": {"last_error": "boom", "memory": {"vram_total": "lots"}}},
])
def test_doctor_renders_unexpected_field_types(sam3_home, monkeypatch, payload):
    sd = _sd()
    monkeypatch.setenv("SAM3_FORCE_DEVICE", "cpu")
    monkeypatch.setattr(sd.bootstrap, "run_doctor", lambda **k: payload)
    dlg = sd.SetupDialog()
    try:
        _wait_idle(dlg)
        dlg._run_doctor()
        _wait_idle(dlg)
        assert "Doctor finished" in dlg._status.get_text(), dlg._status.get_text()
        assert dlg._doctor_grid.get_children()
    finally:
        dlg.destroy()


# -- "Use this daemon" does not block on HTTP ------------------------------- #
def test_use_this_daemon_stops_the_local_one_off_the_gtk_thread(sam3_home, monkeypatch):
    import launcher as L
    sd = _sd()
    monkeypatch.setenv("SAM3_FORCE_DEVICE", "cpu")
    stopped = []

    def slow_restart():
        time.sleep(1.0)                        # a local daemon slow to answer /shutdown
        stopped.append(_on_gtk_thread())

    monkeypatch.setattr(sd, "_restart_daemon_for_new_code", slow_restart)
    dlg = sd.SetupDialog()
    try:
        _wait_idle(dlg)
        dlg._remote_url.set_text("http://127.0.0.1:8765")
        dlg._remote_token.set_text("tok")
        start = time.perf_counter()
        dlg._remote_save.clicked()
        held = time.perf_counter() - start
        assert held < 0.5, "the click held the GTK thread %.1f s" % held
        assert L.configured_remote() == ("127.0.0.1", 8765, "tok")
        assert _wait(lambda: stopped, 5.0)
        assert stopped == [False]
    finally:
        _wait_idle(dlg)
        dlg.destroy()


# -- Reinstall stops the daemon before it rebuilds the environment ----------- #
def test_a_daemon_that_is_still_starting_is_stopped_too(sam3_home, monkeypatch):
    """It holds the environment's files open before it has a runtime.json."""
    sd = _sd()
    launcher = sd.launcher_mod
    info = {"pid": 4242}
    answers = [None, None, info]
    stopped = []
    monkeypatch.setattr(launcher, "read_runtime_info",
                        lambda *_a: answers.pop(0) if answers else info)
    monkeypatch.setattr(launcher, "lock_holder_pid", lambda: 4242)
    monkeypatch.setattr(launcher, "_daemon_process", lambda pid, not_after: True)
    monkeypatch.setattr(launcher, "pid_alive", lambda _pid: not stopped)
    monkeypatch.setattr(launcher, "shutdown_daemon",
                        lambda found, grace_ms: stopped.append(found) or True)
    sd._restart_daemon_for_new_code(wait=5.0)
    assert stopped == [info]


def test_nothing_is_waited_for_when_no_daemon_is_starting(sam3_home):
    sd = _sd()
    started = time.monotonic()
    sd._restart_daemon_for_new_code(wait=5.0)
    assert time.monotonic() - started < 2.0


def test_reinstall_stops_the_daemon_before_the_install_runs(sam3_home, monkeypatch):
    """Windows keeps a running daemon's interpreter and DLLs locked, so a venv
    rebuilt underneath it is left half-deleted."""
    sd = _sd()
    bs = sd.bootstrap
    events = []

    class Installer:
        def __init__(self, plan, **kw):
            self.plan = plan

        def run(self):
            events.append("install")
            return types.SimpleNamespace(ok=True, cancelled=False, failed_step=None,
                                         error=None)

    monkeypatch.setattr(bs, "Installer", Installer)
    monkeypatch.setattr(sd.launcher_mod, "read_runtime_info",
                        lambda *a, **k: {"pid": 1, "port": 1, "token": "t"})
    monkeypatch.setattr(sd.launcher_mod, "shutdown_daemon",
                        lambda info, **k: events.append("stop daemon") or True)
    monkeypatch.setattr(sd.launcher_mod, "delete_runtime_file", lambda *a, **k: None)
    # The daemon's process lives until it is asked to stop, then lingers briefly.
    exits = []
    monkeypatch.setattr(sd.launcher_mod, "pid_alive", lambda pid: not (
        "stop daemon" in events and (exits.append(1) or len(exits) > 3)))
    dlg = sd.SetupDialog()
    try:
        _wait_idle(dlg, 10.0)
        dlg._force_check.set_active(True)
        _wait_idle(dlg, 10.0)
        assert [s.key for s in dlg._plan.steps if s.key == "venv" and s.satisfied is None], \
            "Reinstall does not rebuild the venv"
        dlg._on_install_clicked(dlg._install_button)
        assert _wait(lambda: "install" in events)
        _wait_idle(dlg, 10.0)
        assert events[:2] == ["stop daemon", "install"], events
        assert len(exits) > 3, "the install did not wait for the daemon to exit"
    finally:
        dlg.destroy()
