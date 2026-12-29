"""GIMP-side hardening tests, against the shared ``tests/fake_gimp`` stubs:
the threshold ramp, the "active layer only" upload, the layer-mask and
selection outputs, the overlap merge, item names, and -- by executing the
real ``sam3_gimp.py`` against the stubs plus a fake daemon client -- the
scriptable ``_segment`` flow.

Where a test depends on how real GIMP behaves (a layer copy carrying its
mask, ``flatten()`` refusing an image with nothing visible, PyGObject refusing
a name it cannot encode as UTF-8), the behaviour is modelled in
``tests/fake_gimp/gimp_stubs.py``, which names the GIMP source it follows.
"""

from __future__ import annotations

import enum
import faulthandler
import random
import runpy
import sys
import tracemalloc
import types
from pathlib import Path

import pytest

import gimpbridge
import outputs
from fake_gimp import fake_gimp  # noqa: F401  (pytest fixture)
from outputs import (
    CanvasTransform,
    Instance,
    MaskResult,
    OutputMode,
    OutputOptions,
    PostOps,
    SelectionOp,
    apply_result,
    threshold_table,
)

ENTRY = Path(__file__).resolve().parents[2] / "plugin" / "sam3_gimp" / "sam3_gimp.py"


# =========================================================================== #
# helpers
# =========================================================================== #
def _image(stubs, width=24, height=16):
    img = stubs.Image.new(width, height, stubs.ImageBaseType.RGB)
    layer = stubs.Layer.new(img, "backdrop", width, height, stubs.ImageType.RGB_IMAGE,
                            100.0, stubs.LayerMode.NORMAL)
    layer.fill_bytes(bytes((64, 64, 64)) * (width * height))
    img.insert_layer(layer, None, 0)
    img.set_selected_layers([layer])
    return img, layer


def _result(instances, width, height, prompt="thing"):
    """Canvas, upload and image all the same size: rect_for(inst) == bbox."""
    return MaskResult(instances=list(instances), canvas_from_image=CanvasTransform(1, 1, 0, 0),
                      uploaded=(width, height), source=(width, height), prompt_text=prompt)


def _solid(width, height, value=255):
    return bytes([value]) * (width * height)


def _selection(img):
    return bytes(img.get_selection().get_buffer().data)


def _effective_alpha(layer, x, y):
    """What the layer contributes at layer pixel (x, y): alpha times mask.
    A group has no pixels of its own, so only its mask counts."""
    px = layer.pixel(x, y)
    alpha = px[-1] if layer.has_alpha() and not layer.is_group() else 255
    mask = layer.get_mask()
    if mask is not None and layer.get_apply_mask():
        alpha = alpha * mask.pixel(x, y)[0] // 255
    return alpha


# =========================================================================== #
# the threshold ramp must not run past 0 and 255
# =========================================================================== #
def _unclamped_threshold_table(threshold, softness):
    """The ramp without clamping, for the "unchanged where it fits" guard."""
    t = max(1, min(255, int(threshold)))
    s = max(0, int(softness))
    out = bytearray(256)
    if s == 0:
        for i in range(t, 256):
            out[i] = 255
        return bytes(out)
    lo = t - s / 2.0
    hi = t + s / 2.0
    span = hi - lo
    for i in range(256):
        if i <= lo:
            out[i] = 0
        elif i >= hi:
            out[i] = 255
        else:
            out[i] = int(round(255.0 * (i - lo) / span))
    return bytes(out)


_SOFTNESSES = (0, 1, 2, 3, 5, 16, 31, 32, 33, 64, 96, 127, 128, 200, 255)


class TestThresholdRampStaysInRange:
    def test_zero_stays_out_and_255_stays_in_for_every_threshold(self):
        bad = []
        for t in range(1, 256):
            for s in _SOFTNESSES:
                table = threshold_table(t, s)
                ok = (table[0] == 0 and table[255] == 255
                      and table[t] >= 128 > table[t - 1]
                      and all(table[i] <= table[i + 1] for i in range(255)))
                if not ok:
                    bad.append((t, s, table[0], table[255], table[t], table[t - 1]))
        assert not bad, "(T, softness, out[0], out[255], out[T], out[T-1]): %r" % (bad[:6],)

    def test_unchanged_wherever_the_old_ramp_fitted_inside_0_255(self):
        checked = 0
        for t in range(1, 256):
            for s in (range(0, 256) if t % 17 == 0 else _SOFTNESSES):
                if s / 2.0 <= t and t + s / 2.0 <= 255:
                    assert threshold_table(t, s) == _unclamped_threshold_table(t, s), (t, s)
                    checked += 1
        assert checked > 1000

    def test_a_low_or_high_threshold_selects_the_object_and_not_its_box(self, fake_gimp):
        """A saturated object inside a zero-padded bbox: the padding (mask 0)
        must stay unselected at T=10, and the object (mask 255) fully
        selected at T=255 -- at the default softness of 32."""
        stubs = fake_gimp
        mask = bytearray(16 * 12)
        for y in range(3, 9):
            mask[y * 16 + 4:y * 16 + 12] = b"\xff" * 8
        for threshold in (10, 255):
            img, layer = _image(stubs)
            inst = Instance(0, 0.9, "thing", (4, 2, 20, 14), 16, 12, bytes(mask))
            apply_result(img, _result([inst], 24, 16),
                         OutputOptions(post=PostOps(threshold=threshold), flush_displays=False),
                         layer=layer)
            sel = _selection(img)
            assert sel[7 * 24 + 12] == 255, "T=%d: the object is not fully selected" % threshold
            assert sel[3 * 24 + 5] == 0, "T=%d: the bbox padding is selected" % threshold


# =========================================================================== #
# "Active layer only" uploads the layer's own pixels
# =========================================================================== #
def _pixel(upload, x, y):
    i = (y * upload.width + x) * 3
    return tuple(upload.pixels[i:i + 3])


class TestActiveLayerUpload:
    def _image(self, stubs):
        img = stubs.Image.new(40, 30, stubs.ImageBaseType.RGB)
        bg = stubs.Layer.new(img, "bg", 40, 30, stubs.ImageType.RGB_IMAGE, 100.0,
                             stubs.LayerMode.NORMAL)
        bg.fill_bytes(bytes((10, 20, 30)) * (40 * 30))
        img.insert_layer(bg, None, 0)
        obj = stubs.Layer.new(img, "obj", 20, 10, stubs.ImageType.RGBA_IMAGE, 100.0,
                              stubs.LayerMode.NORMAL)
        obj.fill_bytes(bytes((255, 0, 0, 255)) * (20 * 10))
        obj.set_offsets(15, 12)
        img.insert_layer(obj, None, 0)
        return img, obj

    def _read(self, img, layer):
        return gimpbridge.read_upload_pixels(img, source=gimpbridge.SOURCE_LAYER,
                                             drawable=layer, background=(255, 255, 255))

    def test_a_translucent_layer_uploads_as_its_own_colour(self, fake_gimp):
        img, obj = self._image(fake_gimp)
        obj.set_opacity(30.0)
        upload = self._read(img, obj)
        assert _pixel(upload, 20, 15) == (255, 0, 0)
        assert _pixel(upload, 0, 0) == (255, 255, 255)

    def test_a_hidden_layer_uploads_at_its_own_offsets(self, fake_gimp):
        img, obj = self._image(fake_gimp)
        obj.set_visible(False)
        upload = self._read(img, obj)
        assert _pixel(upload, 20, 15) == (255, 0, 0)
        assert _pixel(upload, 15, 12) == (255, 0, 0)
        for x, y in ((0, 0), (14, 12), (15, 11), (35, 12), (15, 22)):
            assert _pixel(upload, x, y) == (255, 255, 255), (x, y)

    @pytest.mark.parametrize("lock", ["position", "visibility", "content"])
    def test_a_locked_hidden_layer_uploads_too(self, fake_gimp, lock):
        """The work copy has the locks as well, which keep it where it is and
        hidden; the user's layer keeps its own."""
        img, obj = self._image(fake_gimp)
        obj.set_visible(False)
        getattr(obj, "set_lock_" + lock)(True)
        upload = self._read(img, obj)
        assert _pixel(upload, 20, 15) == (255, 0, 0)
        assert _pixel(upload, 0, 0) == (255, 255, 255)
        assert fake_gimp.Gimp.refusals == []
        assert getattr(obj, "get_lock_" + lock)() is True and obj.get_visible() is False

    def test_the_work_copy_is_flattened_visible_opaque_and_normal(self, fake_gimp, monkeypatch):
        stubs = fake_gimp
        img, obj = self._image(stubs)
        obj.set_visible(False)
        obj.set_opacity(30.0)
        obj.set_mode(stubs.LayerMode.MULTIPLY)
        seen = []
        real = stubs.Image.flatten

        def spy(self_):
            seen.append([(l.get_visible(), l.get_opacity(), l.get_mode())
                         for l in self_.get_layers()])
            return real(self_)

        monkeypatch.setattr(stubs.Image, "flatten", spy)
        self._read(img, obj)
        assert seen == [[(True, 100.0, stubs.LayerMode.NORMAL)]]
        # ...and the user's own layer is untouched.
        assert (obj.get_visible(), obj.get_opacity(), obj.get_mode()) == (
            False, 30.0, stubs.LayerMode.MULTIPLY)

    def test_a_flatten_that_returns_no_layer_is_an_error(self, fake_gimp, monkeypatch):
        stubs = fake_gimp
        img, obj = self._image(stubs)
        monkeypatch.setattr(stubs.Image, "flatten", lambda self_: None)
        before = stubs.live_images()
        with pytest.raises(gimpbridge.BridgeError):
            self._read(img, obj)
        assert stubs.live_images() == before


# =========================================================================== #
# a layer mask the layer already had is not thrown away
# =========================================================================== #
class TestAnExistingLayerMaskIsKept:
    def _masked(self, stubs):
        img, layer = _image(stubs)
        mask = layer.create_mask(stubs.AddMaskType.WHITE)
        mask.get_buffer().data[:24 * 8] = bytes(24 * 8)       # the user hid the top half
        layer.add_mask(mask)
        return img, layer

    def _masked_source(self, stubs, kind):
        """:meth:`_masked`, on a plain layer, one with locked pixels, or a group."""
        if kind != "group":
            img, layer = self._masked(stubs)
            layer.set_lock_content(kind == "locked")
            return img, layer
        img, _backdrop = _image(stubs)
        group = stubs.GroupLayer.new(img, "group")
        img.insert_layer(group, None, 0)
        child = stubs.Layer.new(img, "child", 24, 16, stubs.ImageType.RGBA_IMAGE, 100.0,
                                stubs.LayerMode.NORMAL)
        child.fill_bytes(bytes((9, 9, 9, 255)) * (24 * 16))
        img.insert_layer(child, group, 0)
        mask = group.create_mask(stubs.AddMaskType.WHITE)
        mask.get_buffer().data[:24 * 8] = bytes(24 * 8)
        group.add_mask(mask)
        return img, group

    def _full_frame(self):
        return _result([Instance(0, 0.9, "x", (0, 0, 24, 16), 24, 16, _solid(24, 16))], 24, 16)

    def test_layer_copy_brings_the_mask_along(self, fake_gimp):
        img, layer = self._masked(fake_gimp)
        dup = layer.copy()
        assert dup.get_mask() is not None and dup.get_mask() is not layer.get_mask()
        assert _effective_alpha(dup, 3, 3) == 0 and _effective_alpha(dup, 3, 12) == 255

    @pytest.mark.parametrize("duplicate", [True, False], ids=["duplicate", "in-place"])
    def test_what_the_old_mask_hid_stays_hidden(self, fake_gimp, duplicate):
        img, layer = self._masked(fake_gimp)
        applied = apply_result(img, self._full_frame(), OutputOptions(
            mode=OutputMode.LAYER_MASKS, duplicate_layer=duplicate, flush_displays=False),
            layer=layer)
        target = applied.layers[0]
        assert (target is layer) is (not duplicate)
        assert target.get_mask() is not None
        assert _effective_alpha(target, 3, 3) == 0, "pixels the user had masked out reappeared"
        assert _effective_alpha(target, 3, 12) == 255

    @pytest.mark.parametrize("switched_on", [True, False], ids=["mask-on", "mask-off"])
    @pytest.mark.parametrize("kind", ["layer", "locked", "group"])
    @pytest.mark.parametrize("mode,duplicate", [
        (OutputMode.LAYER_MASKS, True),
        (OutputMode.LAYER_MASKS, False),
        (OutputMode.LAYER_GROUPS, True),
    ], ids=["masks-duplicate", "masks-in-place", "groups"])
    def test_the_result_shows_what_the_layer_showed_inside_the_object(
            self, fake_gimp, mode, duplicate, kind, switched_on):
        """A mask that is on keeps hiding the top half; one that is off never
        hid anything.  Outside the object nothing shows either way."""
        img, layer = self._masked_source(fake_gimp, kind)
        layer.set_apply_mask(switched_on)
        result = _result([Instance(0, 0.9, "x", (4, 2, 20, 14), 16, 12, _solid(16, 12))], 24, 16)
        applied = apply_result(img, result, OutputOptions(
            mode=mode, duplicate_layer=duplicate, flush_displays=False), layer=layer)
        target, = applied.layers
        assert target.is_group() is (kind == "group")
        assert target.get_apply_mask() is True
        shown = {(6, 4): 255 if switched_on is False else 0,   # object, old mask black
                 (6, 11): 255,                                 # object, old mask white
                 (1, 4): 0, (1, 11): 0}                        # not the object
        assert {at: _effective_alpha(target, *at) for at in shown} == shown
        assert fake_gimp.Gimp.refusals == []

    @pytest.mark.parametrize("switched_on", [True, False], ids=["mask-on", "mask-off"])
    def test_a_failed_in_place_apply_puts_the_old_mask_back(self, fake_gimp, monkeypatch,
                                                            switched_on):
        img, layer = self._masked(fake_gimp)
        layer.get_mask().get_buffer().data[:256] = bytes(range(256))
        layer.set_apply_mask(switched_on)
        layer.set_edit_mask(False)
        before = bytes(layer.get_mask().get_buffer().data)

        def boom(*_args):
            raise RuntimeError("no memory for the selection")

        monkeypatch.setattr(outputs, "_settle_selection", boom)
        with pytest.raises(RuntimeError):
            apply_result(img, self._full_frame(), OutputOptions(
                mode=OutputMode.LAYER_MASKS, duplicate_layer=False, flush_displays=False),
                layer=layer)
        assert bytes(layer.get_mask().get_buffer().data) == before
        assert layer.get_apply_mask() is switched_on and layer.get_edit_mask() is False
        img.undo()
        img.redo()
        assert img.criticals == []

    @pytest.mark.parametrize("call", ["remove_mask", "add_mask"])
    def test_a_refused_mask_is_an_error_not_a_success(self, fake_gimp, monkeypatch, call):
        stubs = fake_gimp
        img, layer = self._masked(stubs)
        monkeypatch.setattr(stubs.Layer, call, lambda *a: False)
        with pytest.raises(outputs.OutputError, match="refused"):
            apply_result(img, self._full_frame(), OutputOptions(
                mode=OutputMode.LAYER_MASKS, flush_displays=False), layer=layer)
        assert img.get_layers() == [layer]

    def test_undo_brings_back_the_old_mask_and_pixels(self, fake_gimp):
        img, layer = self._masked(fake_gimp)
        old_mask = layer.get_mask()
        pixels, fmt = bytes(layer.get_buffer().data), layer.get_format()
        apply_result(img, self._full_frame(), OutputOptions(
            mode=OutputMode.LAYER_MASKS, duplicate_layer=False, flush_displays=False),
            layer=layer)
        img.undo()
        assert layer.get_mask() is old_mask
        assert (bytes(layer.get_buffer().data), layer.get_format()) == (pixels, fmt)
        img.redo()
        assert img.criticals == []


# =========================================================================== #
# a copy is made without a call GIMP turns down
# =========================================================================== #
@pytest.mark.parametrize("mode", [OutputMode.LAYER_MASKS, OutputMode.LAYER_GROUPS])
@pytest.mark.parametrize("kind", ["plain", "content", "position", "group"])
def test_copying_a_layer_makes_no_refused_call(fake_gimp, kind, mode):
    """Each one is an error message on the user's screen, for an Apply that worked."""
    stubs = fake_gimp
    img, _backdrop = _image(stubs)
    if kind == "group":
        layer = stubs.GroupLayer.new(img, "group")
    else:
        layer = stubs.Layer.new(img, "patch", 10, 8, stubs.ImageType.RGB_IMAGE, 100.0,
                                stubs.LayerMode.NORMAL)
        layer.set_offsets(5, 3)
        if kind != "plain":
            getattr(layer, "set_lock_" + kind)(True)
    img.insert_layer(layer, None, 0)
    result = _result([Instance(0, 0.9, "x", (6, 4, 12, 9), 6, 5, _solid(6, 5))], 24, 16)
    applied = apply_result(img, result, OutputOptions(mode=mode, flush_displays=False),
                           layer=layer)
    copy, = applied.layers
    assert stubs.Gimp.refusals == []
    assert copy.get_offsets() == layer.get_offsets()
    if kind == "plain":
        assert copy.has_alpha()


# =========================================================================== #
# soft mask values arrive unchanged in every image precision
# =========================================================================== #
@pytest.mark.parametrize("precision", ["U8_NON_LINEAR", "U8_LINEAR", "U16_NON_LINEAR",
                                       "FLOAT_LINEAR"])
class TestSoftEdgesInEveryPrecision:
    """The bytes are coverage.  Converted as if they were brightness, the 50 %
    contour of a soft edge moves and the object comes out too small."""

    def _apply(self, stubs, precision, mode, instances):
        img = stubs.Image.new_with_precision(24, 16, stubs.ImageBaseType.RGB,
                                             getattr(stubs.Precision, precision))
        layer = stubs.Layer.new(img, "backdrop", 24, 16, stubs.ImageType.RGB_IMAGE, 100.0,
                                stubs.LayerMode.NORMAL)
        img.insert_layer(layer, None, 0)
        applied = apply_result(img, _result(instances, 24, 16),
                               OutputOptions(mode=mode, flush_displays=False), layer=layer)
        return img, applied

    def _ramp(self):
        """One instance holding every value the threshold ramp produces."""
        return Instance(0, 0.9, "x", (0, 0, 24, 8), 24, 8, bytes(range(64, 256)))

    @pytest.mark.parametrize("mode", [OutputMode.SELECTION, OutputMode.CHANNELS,
                                      OutputMode.LAYER_MASKS, OutputMode.LAYER_GROUPS])
    def test_the_ramp_is_kept(self, fake_gimp, precision, mode):
        img, applied = self._apply(fake_gimp, precision, mode, [self._ramp()])
        if mode == OutputMode.SELECTION:
            written = img.get_selection()
        elif mode == OutputMode.CHANNELS:
            written, = applied.channels
        else:
            written = applied.layers[0].get_mask()
        table = threshold_table(128, 32)
        expected = bytes(table[v] for v in range(64, 256)) + bytes(24 * 8)
        assert bytes(written.get_buffer().data) == expected

    def test_an_overlap_is_merged_from_the_same_values(self, fake_gimp, precision):
        """Merging reads back what an earlier instance wrote."""
        faint = Instance(1, 0.8, "x", (0, 0, 24, 8), 24, 8, _solid(24, 8, 132))
        img, _applied = self._apply(fake_gimp, precision, OutputMode.SELECTION,
                                    [self._ramp(), faint])
        table = threshold_table(128, 32)
        expected = bytes(max(table[v], table[132]) for v in range(64, 256)) + bytes(24 * 8)
        assert _selection(img) == expected


# =========================================================================== #
# Intersect with nothing is nothing; "changed" means changed
# =========================================================================== #
class TestNoSurvivingInstances:
    def _apply(self, stubs, op, prior=True):
        img, layer = _image(stubs)
        if prior:
            img.set_selection_rect(2, 2, 6, 5)
        before = _selection(img)
        applied = apply_result(img, _result([], 24, 16), OutputOptions(
            mode=OutputMode.SELECTION, selection_op=op, flush_displays=False), layer=layer)
        return img, before, applied

    def test_intersect_with_nothing_clears_the_selection(self, fake_gimp):
        img, before, applied = self._apply(fake_gimp, SelectionOp.INTERSECT)
        assert not any(_selection(img)), "A intersected with nothing must be empty"
        assert applied.selection_changed is True

    @pytest.mark.parametrize("op", [SelectionOp.ADD, SelectionOp.SUBTRACT])
    def test_add_or_subtract_nothing_changes_nothing(self, fake_gimp, op):
        img, before, applied = self._apply(fake_gimp, op)
        assert _selection(img) == before
        assert applied.selection_changed is False

    def test_replacing_no_selection_with_nothing_changes_nothing(self, fake_gimp):
        img, before, applied = self._apply(fake_gimp, SelectionOp.REPLACE, prior=False)
        assert not any(_selection(img))
        assert applied.selection_changed is False

    def test_replace_with_nothing_still_clears_a_real_selection(self, fake_gimp):
        img, before, applied = self._apply(fake_gimp, SelectionOp.REPLACE)
        assert not any(_selection(img))
        assert applied.selection_changed is True


# =========================================================================== #
# the overlap merge works in bounded row bands, byte-identically
# =========================================================================== #
class TestOverlapMergeIsBanded:
    def test_max_bytes_matches_numpy_maximum(self):
        np = pytest.importorskip("numpy")
        rng = random.Random(9)
        for trial in range(3000):
            n = rng.choice((0, 1, 2, 7, 8, 9, 63, 64, 65, rng.randrange(0, 600)))
            a = bytes(rng.getrandbits(8) for _ in range(n))
            b = a if trial % 50 == 0 else bytes(rng.getrandbits(8) for _ in range(n))
            expected = np.maximum(np.frombuffer(a, np.uint8), np.frombuffer(b, np.uint8))
            assert outputs._max_bytes(a, b) == expected.tobytes(), (trial, n)

    @pytest.mark.parametrize("band", [1, 7, 64, 1 << 30])
    def test_union_is_byte_identical_whatever_the_band(self, fake_gimp, monkeypatch, band):
        """Random overlapping instances, unioned with bands from one byte (one
        row at a time) to unlimited, against a numpy max-composite."""
        np = pytest.importorskip("numpy")
        stubs = fake_gimp
        monkeypatch.setattr(outputs, "_BAND_BYTES", band, raising=False)
        rng = np.random.default_rng(band % 1000 + 5)
        for _trial in range(60):
            w, h = int(rng.integers(5, 40)), int(rng.integers(5, 40))
            img = stubs.Image.new(w, h, stubs.ImageBaseType.RGB)
            post = PostOps(threshold=int(rng.choice([1, 64, 128, 200, 255])),
                           edge_softness=int(rng.choice([0, 32, 64]))).normalised()
            table = np.frombuffer(threshold_table(post.threshold, post.edge_softness), np.uint8)
            expected = np.zeros((h, w), np.uint8)
            instances = []
            for i in range(int(rng.integers(1, 6))):
                x0, y0 = int(rng.integers(0, w - 1)), int(rng.integers(0, h - 1))
                x1, y1 = int(rng.integers(x0 + 1, w + 1)), int(rng.integers(y0 + 1, h + 1))
                m = rng.integers(0, 256, (y1 - y0, x1 - x0), dtype=np.uint8)
                instances.append(Instance(i, 0.9, "x", (x0, y0, x1, y1), x1 - x0, y1 - y0,
                                          m.tobytes()))
                expected[y0:y1, x0:x1] = np.maximum(expected[y0:y1, x0:x1], table[m])
            scratch = outputs._Scratch(img)
            outputs._union_channel(img, _result(instances, w, h), instances, post, scratch)
            channel = scratch.items[-1]
            assert bytes(channel.get_buffer().data) == expected.tobytes()
            scratch.discard()
            img.delete()

    def test_two_full_frame_overlapping_instances_merge_in_bounded_memory(
            self, fake_gimp, monkeypatch):
        """Merged in bands, the peak is a few bands, not a few images."""
        stubs = fake_gimp
        monkeypatch.setattr(outputs, "_BAND_BYTES", 64 * 1024, raising=False)
        w = h = 2048
        n = w * h
        img = stubs.Image.new(w, h, stubs.ImageBaseType.RGB)
        first = Instance(0, 0.9, "a", (0, 0, w, h), w, h, _solid(w, h, 200))
        second = Instance(1, 0.8, "b", (0, 0, w, h), w, h, bytes(range(256)) * (n // 256))
        post = PostOps().normalised()
        scratch = outputs._Scratch(img)
        tracemalloc.start()
        try:
            outputs._union_channel(img, _result([first, second], w, h), [first, second],
                                   post, scratch)
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        channel = scratch.items[-1]
        table = threshold_table(post.threshold, post.edge_softness)
        row = bytes(max(table[200], table[v]) for v in range(256))
        assert bytes(channel.get_buffer().data[:4096]) == row * 16
        # The channel (n) and the two payloads (2n) are inherent; the merge
        # itself may add a few MiB at most.
        assert peak < 3 * n + 4 * 1024 * 1024, "peak %.1f MiB for a %.1f MiB overlap" % (
            peak / 1048576.0, n / 1048576.0)
        scratch.discard()
        img.delete()


# =========================================================================== #
# item names are safe to hand GIMP
# =========================================================================== #
def _all_names(img):
    names = [c.get_name() for c in img.get_channels()]
    names += [p.get_name() for p in img.get_paths()]
    pending = list(img.get_layers())
    while pending:
        item = pending.pop()
        names.append(item.get_name())
        if item.is_group():
            pending.extend(item.get_children())
    return names


def _assert_clean(name):
    name.encode("utf-8")            # what PyGObject does with a gchar *
    assert name == " ".join(name.split()), repr(name)
    assert not any(ord(c) < 32 or 0x7F <= ord(c) <= 0x9F for c in name), repr(name)
    assert len(name) <= 120, len(name)


_STROKE = {"points": [0.0, 0.0, 4.0, 0.0, 4.0, 4.0]}


class TestItemNames:
    @pytest.mark.parametrize("mode", [OutputMode.CHANNELS, OutputMode.LAYER_MASKS,
                                      OutputMode.LAYER_GROUPS, OutputMode.PATHS])
    @pytest.mark.parametrize("label,prompt", [
        ("car\ud800", "car\ud800"),
        ("", "red\ncar\t\r\x00 \u2028 seat"),
        ("x" * 1000, "y" * 600),
    ], ids=["lone-surrogate", "newlines-and-controls", "very-long"])
    def test_names_from_labels_and_prompts_are_sanitised(self, fake_gimp, mode, label, prompt):
        img, layer = _image(fake_gimp)
        inst = Instance(0, 0.9, label, (2, 2, 10, 8), 8, 6, _solid(8, 6))
        applied = apply_result(img, _result([inst], 24, 16, prompt=prompt),
                               OutputOptions(mode=mode, flush_displays=False),
                               layer=layer, contours={0: [_STROKE]})
        created = [n for n in _all_names(img) if n != "backdrop"]
        assert created, "nothing was created"
        for name in created + list(applied.names):
            _assert_clean(name)

    def test_a_multi_line_prompt_reads_as_one_line(self, fake_gimp):
        img, layer = _image(fake_gimp)
        inst = Instance(0, 0.9, "", (2, 2, 10, 8), 8, 6, _solid(8, 6))
        applied = apply_result(img, _result([inst], 24, 16, prompt="red\n  car"),
                               OutputOptions(mode=OutputMode.CHANNELS, flush_displays=False),
                               layer=layer)
        assert applied.names == ["red car (0.90)"]

    def test_the_name_prefix_keeps_its_space(self, fake_gimp):
        img, layer = _image(fake_gimp)
        inst = Instance(0, 0.9, "car", (2, 2, 10, 8), 8, 6, _solid(8, 6))
        applied = apply_result(img, _result([inst], 24, 16),
                               OutputOptions(mode=OutputMode.CHANNELS, name_prefix="sam3 ",
                                             flush_displays=False), layer=layer)
        assert applied.names == ["sam3 car (0.90)"]


# =========================================================================== #
# a failed Apply leaves a no-op undo step (known limitation)
# =========================================================================== #
@pytest.mark.xfail(strict=True, reason=(
    "Known limitation: the rolled-back "
    "additions and removals are recorded in the Apply's undo group, which GIMP "
    "keeps as one step that does nothing.  libgimp has no call that drops an "
    "undo step, and undo_disable/enable would wipe the user's whole history."))
def test_a_failed_apply_leaves_no_undo_step(fake_gimp, monkeypatch):
    stubs = fake_gimp
    img, layer = _image(stubs)
    real = stubs.Layer.create_mask
    calls = []

    def second_fails(self_, mask_type):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("out of memory")
        return real(self_, mask_type)

    monkeypatch.setattr(stubs.Layer, "create_mask", second_fails)
    result = _result([Instance(0, 0.9, "a", (2, 2, 10, 8), 8, 6, _solid(8, 6)),
                      Instance(1, 0.8, "b", (12, 4, 20, 12), 8, 8, _solid(8, 8))], 24, 16)
    steps = len(img.undo_steps)
    with pytest.raises(RuntimeError):
        apply_result(img, result, OutputOptions(mode=OutputMode.LAYER_GROUPS,
                                                flush_displays=False), layer=layer)
    assert [l.get_name() for l in img.get_layers()] == ["backdrop"]
    assert len(img.undo_steps) == steps


# =========================================================================== #
# the scriptable entry point, executed for real against the stubs
# =========================================================================== #
def _pygobject_available():
    try:
        import gi

        gi.require_version("Gtk", "3.0")
        from gi.repository import GLib, GObject, Gtk  # noqa: F401
    except Exception:
        return False
    return True


class RunMode(enum.Enum):
    INTERACTIVE = 0
    NONINTERACTIVE = 1
    WITH_LAST_VALS = 2


class PDBStatusType(enum.Enum):
    SUCCESS = "success"
    CANCEL = "cancel"
    CALLING_ERROR = "calling-error"
    EXECUTION_ERROR = "execution-error"


class _SensitivityMask(enum.IntFlag):
    DRAWABLE = 1
    DRAWABLES = 2
    NO_DRAWABLES = 4
    NO_IMAGE = 8
    ALWAYS = 15


class _ReturnValues(list):
    """``Gimp.ValueArray``: ``remove(index)`` drops by position."""

    def remove(self, index):
        del self[index]


class _Procedure:
    def new_return_values(self, status, error):
        return _ReturnValues([status, error])


class _Config:
    def __init__(self, **values):
        self.values = {k.replace("_", "-"): v for k, v in values.items()}

    def get_property(self, name):
        if name not in self.values:
            raise TypeError("no property %r" % (name,))
        return self.values[name]


class _Choice:
    @classmethod
    def new(cls):
        return cls()

    def add(self, *args):
        pass


def _result_object(width, height, instances, text):
    """What ``client.run_text`` / ``run_points`` hand back: the header and
    the decoded instances (``.mask``), as ``sam3_gimp._mask_result`` reads them.
    ``instances`` is ``[(score, label, (x0, y0, x1, y1), mask_bytes), ...]``."""
    entries, masks, offset = [], [], 0
    for i, (score, label, bbox, data) in enumerate(instances):
        mw, mh = bbox[2] - bbox[0], bbox[3] - bbox[1]
        assert len(data) == mw * mh
        entries.append(dict(instance_id=i, score=score, label=label, bbox=list(bbox),
                            mask_width=mw, mask_height=mh, blob_offset=offset,
                            blob_length=len(data)))
        masks.append(types.SimpleNamespace(mask=data))
        offset += len(data)
    header = dict(request_id="r", image={"width": width, "height": height},
                  model_canvas={"width": width, "height": height},
                  canvas_from_image={"scale_x": 1.0, "scale_y": 1.0,
                                     "offset_x": 0.0, "offset_y": 0.0},
                  prompt={"kind": "text", "text": text}, instances=entries)
    return types.SimpleNamespace(header=header, instances=masks)


class _FakeClient:
    def __init__(self, make_instances):
        self.make_instances = make_instances
        self.uploads = []
        self.calls = []

    def upload_image(self, pixels, width, height, source_width=None, source_height=None):
        self.uploads.append((width, height))
        return types.SimpleNamespace(image_id="img")

    def _answer(self, text):
        width, height = self.uploads[-1]
        return _result_object(width, height, self.make_instances(width, height), text)

    def run_text(self, image_id, text, **kwargs):
        self.calls.append(("text", text, kwargs))
        return self._answer(text)

    def run_points(self, image_id, points, **kwargs):
        self.calls.append(("points", [dict(p) for p in points], kwargs))
        return self._answer("")


class _Entry:
    """The executed ``sam3_gimp.py`` with its daemon replaced by a fake client."""

    def __init__(self, ns, stubs):
        self.ns = ns
        self.stubs = stubs
        self.client = _FakeClient(lambda w, h: [])
        self.logs = []
        g = ns["_segment"].__globals__
        g["_launch"] = lambda: types.SimpleNamespace(client=self.client, close=lambda: None)
        g["_require_setup"] = lambda procedure, run_mode: None
        g["_log"] = self.logs.append
        self.shown = []
        g["_show_error"] = lambda *a, **k: self.shown.append(a)

    def answer(self, make_instances):
        self.client = _FakeClient(make_instances)

    def run(self, proc, img, drawables, run_mode=RunMode.NONINTERACTIVE, **config):
        values = dict(use_projection=True, output_mode="selection-replace",
                      mask_threshold=128, score_threshold=0.3, max_instances=64)
        values.update(config)
        return self.ns[proc](_Procedure(), run_mode, img, drawables, _Config(**values), None)


def _status(ret):
    return ret[0]


def _count(ret):
    value = ret[1]
    return value.get_value() if hasattr(value, "get_value") else value


def _error_text(ret):
    return str(getattr(ret[1], "message", ret[1]))


@pytest.fixture
def entry(fake_gimp, monkeypatch, sam3_home):
    if not _pygobject_available():
        pytest.skip("PyGObject with the GTK 3 typelib is unavailable")
    import gi

    stubs = fake_gimp
    for name, value in dict(
            RunMode=RunMode, PDBStatusType=PDBStatusType,
            ProcedureSensitivityMask=_SensitivityMask,
            PDBProcType=type("PDBProcType", (), {"PLUGIN": 1}),
            PlugIn=type("PlugIn", (), {"__gtype__": "fake-gtype"}),
            Procedure=_Procedure, ImageProcedure=_Procedure, ProcedureConfig=_Config,
            Choice=_Choice, main=lambda *a, **k: None,
            progress_set_text=lambda *a, **k: None).items():
        monkeypatch.setattr(stubs.Gimp, name, value, raising=False)
    gimpui = types.ModuleType("gi.repository.GimpUi")
    gimpui.init = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "gi.repository.GimpUi", gimpui)
    monkeypatch.setattr(sys.modules["gi.repository"], "GimpUi", gimpui, raising=False)
    require = gi.require_version
    monkeypatch.setattr(gi, "require_version",
                        lambda ns, version: None if ns == "GimpUi" else require(ns, version))
    ns = runpy.run_path(str(ENTRY), run_name="sam3_gimp_under_test")
    try:
        yield _Entry(ns, stubs)
    finally:
        crash_log = ns.get("_CRASH_LOG")
        if crash_log is not None:
            faulthandler.cancel_dump_traceback_later()
            faulthandler.enable(file=sys.__stderr__, all_threads=True)
            crash_log.close()


def _block(bbox, value=255):
    x0, y0, x1, y1 = bbox
    return _solid(x1 - x0, y1 - y0, value)


# --------------------------------------------------------------------------- #
# Paths mode traces only what passes the score filter
# --------------------------------------------------------------------------- #
def test_paths_mode_traces_only_the_instances_that_are_applied(entry, monkeypatch):
    import contours

    traced = []
    real = contours.instance_strokes

    def spy(mask, *args, **kwargs):
        traced.append(len(mask))
        return real(mask, *args, **kwargs)

    monkeypatch.setattr(contours, "instance_strokes", spy)
    entry.answer(lambda w, h: [(0.9, "thing", (2, 2, 10, 8), _block((2, 2, 10, 8)))]
                 + [(0.05, "thing", (0, 0, 24, 16), _block((0, 0, 24, 16), 200))] * 5)
    img, layer = _image(entry.stubs)
    ret = entry.run("run_segment_by_text", img, [layer], text="thing", output_mode="paths")
    assert _status(ret) == PDBStatusType.SUCCESS, _error_text(ret)
    assert traced == [8 * 6], "traced %d masks for 1 applied instance" % len(traced)
    assert len(img.get_paths()) == 1


# --------------------------------------------------------------------------- #
# num-instances is what was written
# --------------------------------------------------------------------------- #
_ALL_MODES = ["selection-replace", "selection-add", "selection-subtract",
              "selection-intersect", "channels", "layer-masks", "layer-groups", "paths"]


@pytest.mark.parametrize("mode", _ALL_MODES)
def test_a_mask_with_nothing_at_the_threshold_leaves_the_image_alone(entry, mode):
    entry.answer(lambda w, h: [(0.9, "thing", (2, 2, 10, 8), _block((2, 2, 10, 8), 120))])
    img, layer = _image(entry.stubs)
    img.set_selection_rect(1, 1, 5, 5)
    before, steps = _selection(img), len(img.undo_steps)
    ret = entry.run("run_segment_by_text", img, [layer], text="thing", output_mode=mode)
    assert _status(ret) == PDBStatusType.EXECUTION_ERROR
    assert "mask threshold" in _error_text(ret)
    assert _selection(img) == before and len(img.undo_steps) == steps
    assert (img.get_layers(), img.get_channels(), img.get_paths()) == ([layer], [], [])


@pytest.mark.parametrize("mode", _ALL_MODES)
def test_an_empty_mask_among_others_is_neither_written_nor_counted(entry, mode):
    full, empty = (2, 2, 10, 8), (12, 4, 20, 12)
    entry.answer(lambda w, h: [(0.9, "thing", full, _block(full)),
                               (0.8, "thing", empty, _block(empty, 100))])
    img, layer = _image(entry.stubs)
    ret = entry.run("run_segment_by_text", img, [layer], text="thing", output_mode=mode)
    assert _status(ret) == PDBStatusType.SUCCESS, _error_text(ret)
    assert _count(ret) == 1
    assert len(img.get_channels()) == (1 if mode == "channels" else 0)
    if mode == "layer-groups":
        assert len(img.get_layers()[0].get_children()) == 1


def test_the_dialog_is_told_about_empty_masks(fake_gimp):
    """``min_area`` was not what dropped them, so they are a note of their own."""
    img, layer = _image(fake_gimp)
    result = _result([Instance(0, 0.9, "x", (2, 2, 10, 8), 8, 6, _solid(8, 6)),
                      Instance(1, 0.8, "x", (12, 4, 20, 12), 8, 8, _solid(8, 8, 100))], 24, 16)
    applied = apply_result(img, result, OutputOptions(flush_displays=False), layer=layer)
    assert (applied.written, applied.dropped) == (1, [])
    assert applied.note == "1 instance(s) had nothing left at this mask threshold"


_THREE = [(0.9, "thing", (2, 2, 8, 6)), (0.8, "thing", (10, 2, 16, 6)),
          (0.7, "thing", (2, 9, 8, 14))]


@pytest.mark.parametrize("mode,created", [
    ("selection-replace", lambda img: 0),
    ("channels", lambda img: len(img.get_channels())),
    ("layer-masks", lambda img: len(img.get_layers()) - 1),
    ("layer-groups", lambda img: len(img.get_layers()[0].get_children())),
    ("paths", lambda img: len(img.get_paths())),
])
def test_num_instances_counts_what_each_mode_wrote(entry, mode, created):
    entry.answer(lambda w, h: [(s, l, b, _block(b)) for s, l, b in _THREE])
    img, layer = _image(entry.stubs)
    ret = entry.run("run_segment_by_text", img, [layer], text="thing", output_mode=mode)
    assert _status(ret) == PDBStatusType.SUCCESS, _error_text(ret)
    assert _count(ret) == 3, "num-instances for three applied instances in %s" % mode
    if mode in ("channels", "layer-groups", "paths"):
        assert created(img) == 3
    elif mode == "layer-masks":
        assert created(img) == 1          # one layer, a union of three


# --------------------------------------------------------------------------- #
# the candidates for one point are alternatives, not parts
# --------------------------------------------------------------------------- #
_PART, _WHOLE = (8, 5, 12, 9), (2, 2, 20, 14)


def _candidates(_w, _h):
    return [(0.4, "", _WHOLE, _block(_WHOLE)), (0.9, "", _PART, _block(_PART))]


@pytest.mark.parametrize("mode", ["selection-replace", "layer-masks"])
def test_merging_modes_use_only_the_best_candidate(entry, mode):
    entry.answer(_candidates)
    img, layer = _image(entry.stubs)
    ret = entry.run("run_segment_by_points", img, [layer], points="10,7,1",
                    output_mode=mode, max_instances=3)
    assert _status(ret) == PDBStatusType.SUCCESS, _error_text(ret)
    assert _count(ret) == 1
    if mode == "layer-masks":
        shown = bytes(img.get_layers()[0].get_mask().get_buffer().data)
    else:
        shown = _selection(img)
    assert shown.count(255) == 4 * 4 and shown.count(0) == 24 * 16 - 4 * 4


@pytest.mark.parametrize("mode", ["channels", "layer-groups", "paths"])
def test_modes_with_one_item_each_keep_every_candidate(entry, mode):
    entry.answer(_candidates)
    img, layer = _image(entry.stubs)
    ret = entry.run("run_segment_by_points", img, [layer], points="10,7,1",
                    output_mode=mode, max_instances=3)
    assert _status(ret) == PDBStatusType.SUCCESS, _error_text(ret)
    assert _count(ret) == 2


# --------------------------------------------------------------------------- #
# a scripted call does not pop up a message
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("run_mode,expect_message", [
    (RunMode.NONINTERACTIVE, False),
    (RunMode.WITH_LAST_VALS, True),
])
def test_the_score_report_message_is_for_people_not_scripts(entry, run_mode, expect_message):
    entry.answer(lambda w, h: [(0.9, "thing", (2, 2, 10, 8), _block((2, 2, 10, 8))),
                               (0.1, "thing", (12, 4, 20, 12), _block((12, 4, 20, 12)))])
    img, layer = _image(entry.stubs)
    del entry.stubs.Gimp.calls[:]
    ret = entry.run("run_segment_by_text", img, [layer], run_mode=run_mode, text="thing")
    assert _status(ret) == PDBStatusType.SUCCESS, _error_text(ret)
    messages = [args for name, args in entry.stubs.Gimp.calls if name == "message"]
    assert bool(messages) is expect_message, messages
    assert any("1 above 0.30" in line for line in entry.logs), entry.logs


# --------------------------------------------------------------------------- #
# script coordinates are held to the image
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("config,expected", [
    (dict(points="5000,-20,1"), "outside the image"),
    (dict(points="5,5,1;25,3,1"), "outside the image"),
    (dict(points="", box="nan,nan,nan,nan"), "not a finite number"),
    (dict(points="", box="0,0,inf,5"), "not a finite number"),
    (dict(points="", box="100,100,200,200"), "outside the image"),
    (dict(points="", box="-50,-50,0,9999"), "outside the image"),
])
def test_bad_script_coordinates_are_refused_before_anything_is_sent(entry, config, expected):
    entry.answer(lambda w, h: [(0.9, "", (2, 2, 10, 8), _block((2, 2, 10, 8)))])
    img, layer = _image(entry.stubs)
    ret = entry.run("run_segment_by_points", img, [layer], **config)
    assert _status(ret) == PDBStatusType.EXECUTION_ERROR
    assert expected in _error_text(ret), _error_text(ret)
    assert entry.client.calls == [] and entry.client.uploads == []


@pytest.mark.parametrize("config,points,box", [
    (dict(points="", box="-50,-50,9999,9999"), [], [0.0, 0.0, 24.0, 16.0]),
    (dict(points="", box="3,4,30,10"), [], [3.0, 4.0, 24.0, 10.0]),
    (dict(points="0,0,1;24,16,0"), [(0.0, 0.0, 1), (24.0, 16.0, 0)], None),
])
def test_coordinates_on_the_image_are_sent_with_boxes_clipped(entry, config, points, box):
    entry.answer(lambda w, h: [(0.9, "", (2, 2, 10, 8), _block((2, 2, 10, 8)))])
    img, layer = _image(entry.stubs)
    ret = entry.run("run_segment_by_points", img, [layer], **config)
    assert _status(ret) == PDBStatusType.SUCCESS, _error_text(ret)
    (kind, sent, kwargs), = entry.client.calls
    assert [(p["x"], p["y"], p["label"]) for p in sent] == points
    assert kwargs["box"] == box


def test_parse_box_refuses_nan_and_infinity(entry):
    parse_box, error = entry.ns["parse_box"], entry.ns["Sam3Error"]
    for spec in ("nan,0,5,5", "0,0,inf,5", "nan,nan,nan,nan", "-inf,0,5,5", "0,0,5,1e999"):
        with pytest.raises(error):
            parse_box(spec)
    assert parse_box("1,2,3,4") == [1.0, 2.0, 3.0, 4.0]
