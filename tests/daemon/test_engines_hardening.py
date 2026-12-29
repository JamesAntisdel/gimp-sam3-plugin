"""Hardening tests for the model manager, the engines and ``masks.py``.

Tests described as guards pin behaviour that must not change.  The torch
engines are driven through the numpy-backed fake
torch in ``test_engines.py``, loaded here by path because the suite runs in
``importlib`` mode and test directories are not packages.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import logging
import math
import os
import pathlib
import random
import sys
import types
from array import array

import pytest

from sam3gimpd import masks, modelmgr
from sam3gimpd.engines import base as engine_base
from sam3gimpd.engines import TorchEngine
from sam3gimpd.engines.base import (
    DEFAULT_CROP_EPSILON,
    CanvasMask,
    EncodedImage,
    ImageData,
    build_instances,
    default_canvas_for,
)
from sam3gimpd.engines.stub import StubEngine
from sam3gimpd.types import (
    ApiError,
    BBox,
    CanvasTransform,
    ErrorCode,
    Point,
    PointPrompt,
    Size,
    TextPrompt,
    unpack_result,
)

_HERE = pathlib.Path(__file__).resolve().parent


def _load_engine_tests():
    spec = importlib.util.spec_from_file_location("_engine_test_helpers",
                                                  _HERE / "test_engines.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: ``tests/daemon/test_engines.py``: the fake torch and the fake SAM 3 models.
TE = _load_engine_tests()

IMAGE_W, IMAGE_H = 64, 48
HUB_REPO = "models--facebook--sam3"

#: Coordinates past a format's range are cast on purpose here, to make the inf
#: the model would see.
pytestmark = pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")


# --------------------------------------------------------------------------- #
# fixtures and helpers
# --------------------------------------------------------------------------- #
@pytest.fixture
def fake_torch(monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(modelmgr, "_PROBE",
                        modelmgr.TorchProbe(available=True, version="0.0-fake",
                                            transformers_available=True,
                                            torchvision_available=True))
    torch, modules = TE._make_fake_torch(np)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    torch.np = np
    return torch


@pytest.fixture
def image_data(make_rgb) -> ImageData:
    return ImageData(image_id="a" * 32, width=IMAGE_W, height=IMAGE_H,
                     pixels=make_rgb(IMAGE_W, IMAGE_H, seed=1))


@pytest.fixture
def clean_env(sam3_home, monkeypatch, tmp_path):
    """No weights anywhere, no hub variables, and a private ``~``."""
    for var in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE",
                "HF_ENDPOINT", modelmgr.ENV_WEIGHTS_DIR, modelmgr.ENV_DEVICE,
                modelmgr.ENV_DTYPE):
        monkeypatch.delenv(var, raising=False)
    home = tmp_path / "user-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # expanduser on Windows
    return types.SimpleNamespace(base=sam3_home, home=home, tmp=tmp_path)


def _encoded(image_data):
    canvas, tf = default_canvas_for(image_data.size)
    return EncodedImage(image_data.image_id, image_data.size, canvas, tf, image_data.pixels)


def _engine(torch, dtype="float32", state=None, sam3=None, tracker=None,
            pcs_processor=None):
    """``TorchEngine`` over the fakes, with the model classes swappable."""
    state = {} if state is None else state
    sam3 = sam3 or TE._FakeSam3
    tracker = tracker or TE._FakeTracker
    pcs_processor = pcs_processor or TE._FakeSam3Processor
    mgr = modelmgr.ModelManager(device="cuda", dtype=dtype, configure_hf=False)
    mgr.ensure_available = lambda: None
    loads, models = [], []

    def _load(half, dtype_name):
        loads.append((half, dtype_name))
        dt = getattr(torch, dtype_name)
        if half == "pvs":
            model, processor = tracker(torch, dt, state), TE._FakeTrackerProcessor(torch)
        else:
            model, processor = sam3(torch, dt, state), pcs_processor(torch)
        models.append(model)
        return modelmgr._Loaded(half, model, processor, dtype_name, "cuda")

    mgr._load_locked = _load
    return TorchEngine(manager=mgr), loads, models


def _checkpoint(path, *, config=True, safetensors=True, bin_weights=False):
    path.mkdir(parents=True, exist_ok=True)
    if config:
        (path / "config.json").write_text("{}")
        (path / "processor_config.json").write_text("{}")
        (path / "tokenizer.json").write_text("{}")
    if safetensors:
        (path / "model.safetensors").write_bytes(b"\0")
    if bin_weights:
        (path / "pytorch_model.bin").write_bytes(b"\0")
    return path


def _snapshot(hub_root, rev="rev-a", *, complete=True, ref=True, mtime=None):
    """A ``huggingface_hub`` cache entry for facebook/sam3 under ``hub_root``."""
    repo = pathlib.Path(hub_root) / HUB_REPO
    snap = repo / "snapshots" / rev
    if complete:
        _checkpoint(snap)
    else:
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "config.json").write_text("{}")
        (snap / "processor_config.json").write_text("{}")
        (snap / "tokenizer.json").write_text("{}")
    if ref:
        (repo / "refs").mkdir(parents=True, exist_ok=True)
        (repo / "refs" / "main").write_text(rev)
    if mtime is not None:
        os.utime(snap, (mtime, mtime))
    return snap


class _FakeTransformers:
    """A ``transformers`` module whose ``from_pretrained`` calls are scripted.

    ``model_load(source, kwargs)`` decides what the model class does, and
    ``missing`` maps a model class name to the weights its checkpoint lacks;
    every call is recorded in ``calls`` as ``(class name, source, kwargs)``.
    """

    def __init__(self, model_load=None, missing=None):
        self.calls = []
        self.module = types.ModuleType("transformers")
        self.module.__version__ = "5.16.1-fake"
        outer = self

        class _Model:
            def to(self, device):
                return self

            def eval(self):
                return self

        def _model_class(name):
            class _Cls:
                @classmethod
                def from_pretrained(cls, source, **kwargs):
                    outer.calls.append((name, source, dict(kwargs)))
                    if model_load is not None:
                        model_load(source, kwargs)
                    if not kwargs.get("output_loading_info"):
                        return _Model()
                    return _Model(), {"missing_keys": set((missing or {}).get(name, ()))}
            return _Cls

        def _processor_class(name):
            class _Cls:
                @classmethod
                def from_pretrained(cls, source, **kwargs):
                    outer.calls.append((name, source, dict(kwargs)))
                    return object()
            return _Cls

        for name in ("Sam3Model", "Sam3TrackerModel"):
            setattr(self.module, name, _model_class(name))
        for name in ("Sam3Processor", "Sam3TrackerProcessor"):
            setattr(self.module, name, _processor_class(name))


@pytest.fixture
def fake_transformers(monkeypatch, fake_torch):
    def _install(model_load=None, missing=None):
        fake = _FakeTransformers(model_load, missing)
        monkeypatch.setitem(sys.modules, "transformers", fake.module)
        return fake
    return _install


# --------------------------------------------------------------------------- #
# where the weights are
# --------------------------------------------------------------------------- #
class TestWeightsLocation:
    """``weights_available`` and ``resolve_model_id`` must agree on one rule:
    a complete checkpoint directory, found by path, or nothing."""

    def test_an_interrupted_download_is_not_weights(self, clean_env):
        blobs = clean_env.base / "hf" / "hub" / HUB_REPO / "blobs"
        blobs.mkdir(parents=True)
        (blobs / "abc123.incomplete").write_bytes(b"x")
        assert modelmgr.weights_available() is False
        assert modelmgr.resolve_model_id() == modelmgr.DEFAULT_MODEL_ID

    @pytest.mark.skipif(not hasattr(os, "symlink") or sys.platform.startswith("win"),
                        reason="hub snapshots are symlinks on POSIX")
    def test_a_snapshot_whose_blob_never_arrived_is_not_weights(self, clean_env):
        """The hub links ``snapshots/<rev>/model.safetensors`` to a blob that
        is still ``<sha>.incomplete`` while downloading."""
        repo = clean_env.base / "hf" / "hub" / HUB_REPO
        snap = repo / "snapshots" / "rev-a"
        snap.mkdir(parents=True)
        (repo / "blobs").mkdir()
        (repo / "blobs" / "cfg").write_text("{}")
        (repo / "blobs" / "sha.incomplete").write_bytes(b"x")
        os.symlink(repo / "blobs" / "cfg", snap / "config.json")
        os.symlink(repo / "blobs" / "sha", snap / "model.safetensors")   # dangling
        for name in ("processor_config.json", "tokenizer.json"):
            (snap / name).write_text("{}")
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text("rev-a")
        assert modelmgr.weights_available() is False
        (repo / "blobs" / "sha.incomplete").rename(repo / "blobs" / "sha")
        assert modelmgr.resolve_model_id() == str(snap)

    def test_a_copy_in_the_default_user_cache_is_loaded_by_path(self, clean_env):
        """The daemon pins HF_HOME to ``<base>/hf``; a checkpoint the user
        downloaded earlier to ``~/.cache/huggingface`` must be loaded from where
        it is, not looked up by hub id in the (empty) pinned cache."""
        snap = _snapshot(clean_env.home / ".cache" / "huggingface" / "hub")
        modelmgr.configure_hf_env()
        assert os.environ["HF_HOME"].startswith(str(clean_env.base))
        assert modelmgr.weights_available() is True
        assert modelmgr.resolve_model_id() == str(snap)

    def test_hf_hub_cache_is_consulted(self, clean_env, monkeypatch):
        snap = _snapshot(clean_env.tmp / "elsewhere")
        monkeypatch.setenv("HF_HUB_CACHE", str(clean_env.tmp / "elsewhere"))
        assert modelmgr.weights_available() is True
        assert modelmgr.resolve_model_id() == str(snap)

    def test_the_legacy_hub_variable_is_consulted(self, clean_env, monkeypatch):
        snap = _snapshot(clean_env.tmp / "legacy")
        monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(clean_env.tmp / "legacy"))
        assert modelmgr.resolve_model_id() == str(snap)

    def test_transformers_cache_is_not_a_root(self, clean_env, monkeypatch):
        """transformers v5 no longer reads TRANSFORMERS_CACHE."""
        _snapshot(clean_env.tmp / "tc")
        monkeypatch.setenv("TRANSFORMERS_CACHE", str(clean_env.tmp / "tc"))
        assert modelmgr.weights_available() is False

    def test_roots_are_searched_in_order(self, clean_env, monkeypatch):
        """HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE, <HF_HOME>/hub, ~/.cache."""
        user = _snapshot(clean_env.home / ".cache" / "huggingface" / "hub", "user")
        pinned = _snapshot(clean_env.base / "hf" / "hub", "pinned")
        legacy = _snapshot(clean_env.tmp / "legacy", "legacy")
        current = _snapshot(clean_env.tmp / "current", "current")
        monkeypatch.setenv("HF_HUB_CACHE", str(clean_env.tmp / "current"))
        monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(clean_env.tmp / "legacy"))
        assert modelmgr.resolve_model_id() == str(current)
        monkeypatch.delenv("HF_HUB_CACHE")
        assert modelmgr.resolve_model_id() == str(legacy)
        monkeypatch.delenv("HUGGINGFACE_HUB_CACHE")
        assert modelmgr.resolve_model_id() == str(pinned)
        custom = _snapshot(clean_env.tmp / "custom-hf" / "hub", "custom")
        monkeypatch.setenv("HF_HOME", str(clean_env.tmp / "custom-hf"))
        assert modelmgr.resolve_model_id() == str(custom), "an HF_HOME the user set wins"
        monkeypatch.setenv("HF_HOME", str(clean_env.tmp / "empty-hf"))
        assert modelmgr.resolve_model_id() == str(user)

    def test_refs_main_is_used_when_complete_else_the_newest_complete(self, clean_env):
        hub = clean_env.base / "hf" / "hub"
        old = _snapshot(hub, "old", ref=False, mtime=1_000_000)
        new = _snapshot(hub, "new", ref=False, mtime=2_000_000)
        _snapshot(hub, "broken", complete=False, ref=False, mtime=3_000_000)
        refs = hub / HUB_REPO / "refs"
        refs.mkdir()
        (refs / "main").write_text("old\n")
        assert modelmgr.resolve_model_id() == str(old)
        (refs / "main").write_text("broken")
        assert modelmgr.resolve_model_id() == str(new)
        (refs / "main").unlink()
        assert modelmgr.resolve_model_id() == str(new)

    def test_a_snapshot_without_its_processor_files_is_not_weights(self, clean_env):
        """A download that stopped after the weights: loading it would fail on
        every request, so Setup must offer the download again."""
        snap = _snapshot(clean_env.base / "hf" / "hub")
        for name in ("processor_config.json", "tokenizer.json"):
            (snap / name).unlink()
        assert modelmgr.weights_available() is False
        assert modelmgr.resolve_model_id() == modelmgr.DEFAULT_MODEL_ID
        (snap / "processor_config.json").write_text("{}")
        assert modelmgr.weights_available() is False, "the tokenizer is missing too"
        (snap / "tokenizer_config.json").write_text("{}")
        assert modelmgr.resolve_model_id() == str(snap)

    def test_a_local_checkpoint_needs_weights_and_still_wins(self, clean_env, monkeypatch):
        local = _checkpoint(clean_env.tmp / "local", safetensors=False)
        monkeypatch.setenv(modelmgr.ENV_WEIGHTS_DIR, str(local))
        snap = _snapshot(clean_env.base / "hf" / "hub")
        assert modelmgr.local_checkpoint() is None, "config.json alone is not a checkpoint"
        assert modelmgr.resolve_model_id() == str(snap)
        (local / "model.safetensors").write_bytes(b"\0")
        assert modelmgr.local_checkpoint() == str(local)
        assert modelmgr.resolve_model_id() == str(local)

    def test_describe_reports_the_resolved_path(self, clean_env):
        snap = _snapshot(clean_env.base / "hf" / "hub")
        info = modelmgr.ModelManager(configure_hf=False).describe()
        assert info["weights_available"] is True
        assert info["resolved_model_id"] == str(snap)

    def test_the_load_reads_the_snapshot_by_path_whatever_hf_home(self, clean_env,
                                                                   monkeypatch,
                                                                   fake_transformers):
        snap = _snapshot(clean_env.home / ".cache" / "huggingface" / "hub")
        monkeypatch.setenv("HF_HOME", str(clean_env.tmp / "unrelated"))
        fake = fake_transformers()
        mgr = modelmgr.ModelManager(device="cpu", dtype="float32", configure_hf=False)
        mgr._load_locked("pcs", "float32")
        assert [(c[0], c[1], c[2]["local_files_only"]) for c in fake.calls] == [
            ("Sam3Model", str(snap), True), ("Sam3Processor", str(snap), True)]


# --------------------------------------------------------------------------- #
# one request-dependent error must not disable embedding reuse for good
# --------------------------------------------------------------------------- #
class _PoisonSam3(TE._FakeSam3):
    """Refuses every forward pass, whatever the vision source, while poisoned."""

    def __call__(self, **kw):
        if self.state.get("poison"):
            self.forward_calls.append(dict(kw))
            raise ValueError("Sequence length must be less than max_position_embeddings")
        return super().__call__(**kw)


class _PoisonTracker(TE._FakeTracker):
    def __call__(self, **kw):
        if self.state.get("poison"):
            self.forward_calls.append(dict(kw))
            raise ValueError("some request-dependent problem")
        return super().__call__(**kw)


class TestEmbeddingReuseLatch:
    CLICK = PointPrompt(request_id="r", points=[Point(10.0, 10.0, 1)])

    def test_a_failing_text_prompt_does_not_disable_vision_reuse(self, fake_torch,
                                                                  image_data):
        state = {}
        engine, _loads, models = _engine(fake_torch, state=state, sam3=_PoisonSam3)
        enc = engine.encode_image(image_data)
        engine.prompt_text(enc, TextPrompt(request_id="r1", text="cat"))
        assert engine.pcs._vision_cache_works is True
        state["poison"] = True
        with pytest.raises(ApiError) as info:
            engine.prompt_text(enc, TextPrompt(request_id="r2", text="x " * 200))
        assert info.value.code == ErrorCode.INFERENCE_FAILED
        state["poison"] = False
        assert engine.pcs._vision_cache_works is True
        engine.prompt_text(enc, TextPrompt(request_id="r3", text="cat"))
        last = models[0].forward_calls[-1]
        assert "vision_embeds" in last and "pixel_values" not in last
        assert models[0].vision_calls == 1

    def test_a_failing_click_does_not_disable_embedding_reuse(self, fake_torch, image_data):
        state = {}
        engine, _loads, models = _engine(fake_torch, state=state, tracker=_PoisonTracker)
        enc = _encoded(image_data)
        engine.prompt_points(enc, self.CLICK)
        assert engine.pvs._embedding_reuse is True
        state["poison"] = True
        with pytest.raises(ApiError):
            engine.prompt_points(enc, self.CLICK)
        state["poison"] = False
        assert engine.pvs._embedding_reuse is True
        assert engine.pvs._embedding_kwarg == "image_embeddings"
        engine.prompt_points(enc, self.CLICK)
        last = models[0].forward_calls[-1]
        assert "image_embeddings" in last and "pixel_values" not in last

    def test_a_refused_cache_still_latches_once_pixels_work(self, fake_torch, image_data):
        """Guard: the latch itself is right when the cache is what failed."""
        engine, _loads, models = _engine(fake_torch, state={"reject_vision_embeds": True})
        enc = engine.encode_image(image_data)
        result = engine.prompt_text(enc, TextPrompt(request_id="r", text="cat"))
        assert result.instances and engine.pcs._vision_cache_works is False


# --------------------------------------------------------------------------- #
# a prompt that is not finite in the model's dtype is the request's fault
# --------------------------------------------------------------------------- #
class _NanOnBadPromptTracker(TE._FakeTracker):
    """Like the real model: a non-finite coordinate poisons the masks."""

    def __call__(self, **kw):
        out = super().__call__(**kw)
        points = kw.get("input_points")
        if points is not None and not self.np.isfinite(points.data).all():
            out.pred_masks.data[...] = self.np.nan
        return out


class _AlwaysNanTracker(TE._FakeTracker):
    """NaN masks whatever the precision: float32 cannot rescue this one."""

    def __call__(self, **kw):
        out = super().__call__(**kw)
        out.pred_masks.data[...] = self.np.nan
        return out


class _BoxTensorSam3Processor(TE._FakeSam3Processor):
    """Emits exemplar boxes as a float tensor, as ``Sam3Processor`` does."""

    def _inputs(self, **kw):
        out = super()._inputs(**kw)
        if kw.get("input_boxes") is not None:
            out["input_boxes"] = self.torch.as_tensor(
                self.np.array(kw["input_boxes"], self.np.float64).astype(self.np.float32))
        return out


class TestNonFinitePrompts:
    def test_move_inputs_refuses_a_prompt_tensor_that_overflows_the_dtype(self, fake_torch):
        np = fake_torch.np
        points = fake_torch.as_tensor(np.array([[[[70000.0, 5.0]]]], np.float32))
        with pytest.raises(ApiError) as info:
            engine_base.move_inputs({"input_points": points}, "cuda", fake_torch.float16)
        assert info.value.code == ErrorCode.BAD_REQUEST
        boxes = fake_torch.as_tensor(np.array([[[0.0, 0.0, np.inf, 4.0]]], np.float32))
        with pytest.raises(ApiError):
            engine_base.move_inputs({"input_boxes": boxes}, "cuda", fake_torch.float32)
        # Finite prompts pass, and are cast.
        ok = engine_base.move_inputs({"input_points": fake_torch.as_tensor(
            np.array([[[[60000.0, 5.0]]]], np.float32))}, "cuda", fake_torch.float16)
        assert ok["input_points"].dtype is fake_torch.float16

    @pytest.mark.parametrize("x", [70000.0, 1e39])
    def test_an_absurd_click_is_a_bad_request_not_a_float32_fallback(self, fake_torch,
                                                                    image_data, x):
        """70000 is finite in float32 but inf in float16; 1e39 is inf in both.
        Neither may reach the model, come back NaN and move the whole process
        to float32."""
        engine, loads, _models = _engine(fake_torch, "float16",
                                         tracker=_NanOnBadPromptTracker)
        with pytest.raises(ApiError) as info:
            engine.prompt_points(_encoded(image_data),
                                 PointPrompt(request_id="r", points=[Point(x, 5.0, 1)]))
        assert info.value.code == ErrorCode.BAD_REQUEST
        assert engine.mgr.dtype == "float16" and engine.mgr.fp32_fallback is False
        assert loads == [("pvs", "float16")]

    def test_float32_is_kept_only_when_it_helps(self, fake_torch, image_data):
        """A NaN that float32 cannot fix either is not a precision problem:
        the manager must go back to half precision rather than stay in
        float32, at twice the memory, for the life of the process."""
        engine, loads, _models = _engine(fake_torch, "float16",
                                         tracker=_AlwaysNanTracker)
        click = PointPrompt(request_id="r", points=[Point(5.0, 5.0, 1)])
        with pytest.raises(ApiError) as info:
            engine.prompt_points(_encoded(image_data), click)
        assert info.value.code == ErrorCode.INFERENCE_FAILED
        assert loads == [("pvs", "float16"), ("pvs", "float32")]
        assert engine.mgr.dtype == "float16"
        assert engine.mgr.fp32_fallback is False
        assert engine.mgr.loaded() == []

    def test_an_absurd_exemplar_box_is_a_bad_request(self, fake_torch, image_data):
        engine, _loads, _models = _engine(fake_torch, "float16",
                                          pcs_processor=_BoxTensorSam3Processor)
        enc = engine.encode_image(image_data)
        with pytest.raises(ApiError) as info:
            engine.prompt_text(enc, TextPrompt(
                request_id="r", text="cat",
                boxes=[{"box": [0.0, 0.0, 1e39, 10.0], "label": 1}]))
        assert info.value.code == ErrorCode.BAD_REQUEST
        assert engine.mgr.fp32_fallback is False


class TestCoordinatePrecision:
    """bfloat16 steps by 4 px from 512 up, so a half-precision tracker still
    takes its coordinates in float32; it normalises them before it casts."""

    @pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
    @pytest.mark.parametrize("state", [{}, {"reject_embeddings": True}],
                             ids=["cached", "from-pixels"])
    def test_clicks_and_boxes_reach_a_half_precision_tracker_unrounded(
            self, fake_torch, make_rgb, dtype, state):
        image = ImageData("c" * 32, 1000, 800, make_rgb(1000, 800, seed=1))
        engine, _loads, models = _engine(fake_torch, dtype, state=state)
        engine.prompt_points(_encoded(image), PointPrompt(
            request_id="r", points=[Point(517.25, 701.5, 1)], box=[513.0, 601.0, 527.0, 703.0]))
        call = models[0].forward_calls[-1]
        assert ("pixel_values" in call) is bool(state)
        assert call["input_points"].tolist() == [[[[517.25, 701.5]]]]
        assert call["input_boxes"].tolist() == [[[513.0, 601.0, 527.0, 703.0]]]


# --------------------------------------------------------------------------- #
# text longer than the text encoder reads
# --------------------------------------------------------------------------- #
class _TokenizingSam3Processor(TE._FakeSam3Processor):
    """One token per word, between a start and an end marker."""

    def tokenizer(self, text):
        return {"input_ids": [0] + [1] * len(text.split()) + [2]}


class _ShortTextSam3(TE._FakeSam3):
    config = types.SimpleNamespace(
        text_config=types.SimpleNamespace(max_position_embeddings=32))


class TestTokenLimit:
    def _engine(self, fake_torch):
        return _engine(fake_torch, sam3=_ShortTextSam3, pcs_processor=_TokenizingSam3Processor)

    def test_text_over_the_limit_is_a_bad_request_before_the_image_is_encoded(
            self, fake_torch, image_data):
        engine, _loads, models = self._engine(fake_torch)
        stages = []
        with pytest.raises(ApiError) as info:
            engine.prompt_text(_encoded(image_data),
                               TextPrompt(request_id="r", text="x " * 31),
                               lambda _p, stage: stages.append(stage))
        assert info.value.code == ErrorCode.BAD_REQUEST
        assert info.value.detail == {"tokens": 33, "max_tokens": 32}
        assert models[0].vision_calls == 0 and models[0].forward_calls == []
        assert set(stages) == {engine_base.Stage.LOADING_MODEL}

    def test_text_at_the_limit_is_accepted(self, fake_torch, image_data):
        engine, _loads, _models = self._engine(fake_torch)
        result = engine.prompt_text(_encoded(image_data),
                                    TextPrompt(request_id="r", text="x " * 30))
        assert result.instances


# --------------------------------------------------------------------------- #
# PCS upsamples only what can reach the wire, a chunk at a time
# --------------------------------------------------------------------------- #
class _ManyQuerySam3(TE._FakeSam3):
    """Forty confident queries, each a distinct non-empty blob."""

    QUERIES = 40

    def __call__(self, **kw):
        np, t = self.np, self.torch
        self.forward_calls.append(dict(kw))
        masks = np.full((1, self.QUERIES, 8, 8), -6.0, np.float32)
        for q in range(self.QUERIES):
            y, x = q % 6, (q // 6) % 6
            masks[0, q, y:y + 3, x:x + 3] = 4.0
        logits = np.linspace(4.0, 0.5, self.QUERIES, dtype=np.float32)
        return types.SimpleNamespace(
            pred_logits=t.as_tensor(logits[None], dtype=self.dtype),
            pred_masks=t.as_tensor(masks, dtype=self.dtype),
            presence_logits=None)


@pytest.fixture
def engine_upsamples(fake_torch, monkeypatch):
    """Row counts of every canvas upsample the *engine* asks for.  The fake
    processor's own resize is ``(1, N, h, w)``; the engine's is ``(N, 1, h, w)``."""
    functional = sys.modules["torch.nn.functional"]
    real = functional.interpolate
    rows = []

    def _spy(t, size=None, **kw):
        if t.shape[1] == 1:
            rows.append(int(t.shape[0]))
        return real(t, size=size, **kw)

    monkeypatch.setattr(functional, "interpolate", _spy)
    return rows


class TestPcsUpsamplesOnlyWhatItReturns:
    def test_max_instances_is_applied_before_the_upsample(self, fake_torch, image_data,
                                                          engine_upsamples):
        engine, _loads, _models = _engine(fake_torch)
        enc = engine.encode_image(image_data)
        result = engine.prompt_text(enc, TextPrompt(request_id="r", text="cat",
                                                    score_threshold=0.0, max_instances=1))
        assert len(result.instances) == 1 and result.truncated is True
        assert result.instances[0].score == pytest.approx(1 / (1 + math.exp(-4.0)), rel=1e-6)
        # Four queries pass a threshold of 0; one is wanted, and one more
        # decides whether the result was truncated.
        assert sum(engine_upsamples) <= 2, engine_upsamples

    def test_the_processor_upsamples_nothing(self, fake_torch, image_data, monkeypatch):
        """Given ``target_sizes`` it would upsample every query it keeps."""
        functional = sys.modules["torch.nn.functional"]
        real = functional.interpolate
        masks_upsampled = []

        def _spy(t, size=None, **kw):
            masks_upsampled.append(int(t.shape[0]) * int(t.shape[1]))
            return real(t, size=size, **kw)

        monkeypatch.setattr(functional, "interpolate", _spy)
        engine, _loads, _models = _engine(fake_torch, sam3=_ManyQuerySam3)
        enc = engine.encode_image(image_data)
        engine.prompt_text(enc, TextPrompt(request_id="r", text="cat", score_threshold=0.0,
                                           max_instances=1))
        assert sum(masks_upsampled) <= 2, masks_upsampled

    def test_the_binarised_fallback_is_binarised_at_canvas_size(self, fake_torch,
                                                                image_data):
        """Guard: a mask binarised at the model's size and then upsampled would
        have blurred, blocky edges."""
        class _KeepsFewer(TE._FakeSam3Processor):
            def post_process_instance_segmentation(self, outputs, threshold=0.5, **kw):
                return super().post_process_instance_segmentation(
                    outputs, threshold=max(threshold, 0.9), **kw)

        engine, _loads, _models = _engine(fake_torch, pcs_processor=_KeepsFewer)
        enc = engine.encode_image(image_data)
        result = engine.prompt_text(enc, TextPrompt(request_id="r", text="cat",
                                                    score_threshold=0.0))
        assert engine.pcs._soft_masks is False
        assert len(result.instances) == 1
        assert set(result.instances[0].mask) == {0, 255}

    def test_masks_are_quantised_in_bounded_chunks(self, fake_torch, image_data,
                                                   engine_upsamples):
        engine, _loads, _models = _engine(fake_torch, sam3=_ManyQuerySam3)
        enc = engine.encode_image(image_data)
        result = engine.prompt_text(enc, TextPrompt(request_id="r", text="cat",
                                                    score_threshold=0.0, max_instances=64))
        assert len(result.instances) == _ManyQuerySam3.QUERIES
        assert result.truncated is False
        assert sum(engine_upsamples) == _ManyQuerySam3.QUERIES
        assert max(engine_upsamples) < _ManyQuerySam3.QUERIES, engine_upsamples

    def test_a_smaller_limit_returns_a_prefix_of_the_full_answer(self, fake_torch,
                                                                 image_data):
        """Guard: selecting before upsampling changes cost, not output."""
        engine, _loads, _models = _engine(fake_torch, sam3=_ManyQuerySam3)
        enc = engine.encode_image(image_data)

        def run(limit):
            r = engine.prompt_text(enc, TextPrompt(request_id="r", text="cat",
                                                   score_threshold=0.0,
                                                   max_instances=limit))
            return [(i.score, i.bbox.to_list(), i.mask) for i in r.instances], r.truncated

        full, _ = run(64)
        some, truncated = run(5)
        assert some == full[:5] and truncated is True


# --------------------------------------------------------------------------- #
# a TypeError inside a load is a load failure, not a reason to load twice
# --------------------------------------------------------------------------- #
class TestLoadTypeError:
    def _mgr(self):
        return modelmgr.ModelManager(device="cpu", dtype="float32", configure_hf=False,
                                     local_files_only=True)

    def test_an_unrelated_type_error_is_wrapped_and_not_retried(self, clean_env,
                                                               fake_transformers):
        def load(source, kwargs):
            if "dtype" in kwargs:
                raise TypeError("'NoneType' object is not subscriptable")
            raise OSError("corrupt checkpoint")

        fake = fake_transformers(load)
        mgr = self._mgr()
        with pytest.raises(ApiError) as info:
            mgr._load_locked("pcs", "float32")
        assert info.value.code == ErrorCode.MODEL_LOAD_FAILED
        assert mgr._last_error and mgr._last_error.startswith("TypeError")
        assert [c[0] for c in fake.calls] == ["Sam3Model"], "loaded twice"

    def test_a_refused_dtype_keyword_retries_and_its_failure_is_wrapped(self, clean_env,
                                                                       fake_transformers):
        def load(source, kwargs):
            if "dtype" in kwargs:
                raise TypeError("__init__() got an unexpected keyword argument 'dtype'")
            raise OSError("corrupt checkpoint")

        fake = fake_transformers(load)
        mgr = self._mgr()
        with pytest.raises(ApiError) as info:
            mgr._load_locked("pcs", "float32")
        assert info.value.code == ErrorCode.MODEL_LOAD_FAILED
        assert mgr._last_error == "OSError: corrupt checkpoint"
        assert ["torch_dtype" in c[2] for c in fake.calls] == [False, True]

    def test_a_refused_dtype_keyword_retries_with_torch_dtype(self, clean_env,
                                                              fake_transformers):
        """Guard: the transformers <5 spelling still works."""
        def load(source, kwargs):
            if "dtype" in kwargs:
                raise TypeError("__init__() got an unexpected keyword argument 'dtype'")

        fake = fake_transformers(load)
        entry = self._mgr()._load_locked("pvs", "float32")
        assert entry.model is not None
        assert [c[0] for c in fake.calls] == ["Sam3TrackerModel", "Sam3TrackerModel",
                                              "Sam3TrackerProcessor"]


# --------------------------------------------------------------------------- #
# empty masks are dropped before max_instances, not after
# --------------------------------------------------------------------------- #
class _EmptyTopQuerySam3(TE._FakeSam3):
    """The best-scoring query's mask is nothing at all."""

    def __call__(self, **kw):
        out = super().__call__(**kw)
        out.pred_masks.data[0, 0] = -20.0
        return out


class TestEmptiesBeforeTruncation:
    CANVAS = Size(4, 4)

    def _masks(self, as_array=False):
        full = b"\xff" * 16
        empty = bytes(16)
        if as_array:
            np = pytest.importorskip("numpy")
            full = np.frombuffer(full, np.uint8).reshape(4, 4)
            empty = np.frombuffer(empty, np.uint8).reshape(4, 4)
        return [CanvasMask(0.9, empty), CanvasMask(0.8, empty), CanvasMask(0.7, full)]

    @pytest.mark.parametrize("as_array", [False, True])
    def test_two_empty_masks_do_not_hide_a_real_one(self, as_array):
        out, truncated = build_instances(self.CANVAS, self._masks(as_array), max_instances=2)
        assert [i.score for i in out] == [0.7]
        assert truncated is False

    def test_truncated_means_a_real_mask_was_dropped(self):
        masks_ = self._masks() + [CanvasMask(0.6, b"\x80" * 16), CanvasMask(0.5, bytes(16))]
        out, truncated = build_instances(self.CANVAS, masks_, max_instances=1)
        assert [i.score for i in out] == [0.7] and truncated is True
        out, truncated = build_instances(self.CANVAS, masks_, max_instances=2)
        assert [i.score for i in out] == [0.7, 0.6] and truncated is False

    def test_encode_result_drops_empties_before_truncating(self):
        items = [masks.SoftInstance(mask=bytes(16), score=0.9, width=4, height=4),
                 masks.SoftInstance(mask=bytes(16), score=0.8, width=4, height=4),
                 masks.SoftInstance(mask=b"\xff" * 16, score=0.7, width=4, height=4)]
        header, _frame = masks.encode_result("j", "r", "a" * 32, "pcs", (4, 4), (4, 4),
                                             items, max_instances=2, kind="u8")
        assert [i.score for i in header.instances] == [0.7]
        assert header.truncated is False

    def test_pcs_skips_an_empty_top_mask(self, fake_torch, image_data):
        engine, _loads, _models = _engine(fake_torch, sam3=_EmptyTopQuerySam3)
        enc = engine.encode_image(image_data)
        result = engine.prompt_text(enc, TextPrompt(request_id="r", text="cat",
                                                    score_threshold=0.0, max_instances=1))
        assert len(result.instances) == 1
        assert max(result.instances[0].mask) >= DEFAULT_CROP_EPSILON


# --------------------------------------------------------------------------- #
# the stub survives any finite prompt and never sends an empty mask
# --------------------------------------------------------------------------- #
class TestStubExtremes:
    @pytest.fixture
    def stub(self):
        return StubEngine(latency_scale=0.0)

    def _check(self, result, image_id):
        result.validate()
        header, blob = unpack_result(result.to_frame("j", "r", image_id))
        for inst in header.instances:
            assert max(inst.mask_bytes(blob)) >= DEFAULT_CROP_EPSILON, inst.bbox.to_list()
        return header

    @pytest.mark.parametrize("prompt", [
        PointPrompt("r", [], [-1e308, -1e308, 1e308, 1e308], True, 3),
        PointPrompt("r", [Point(1e308, 1.0, 1), Point(1e308, 2.0, 1)], None, True, 3),
        PointPrompt("r", [Point(-1e308, -1e308, 1), Point(1e308, 1e308, 1)], None, True, 3),
        PointPrompt("r", [Point(1e300, 1e300, 1)], None, True, 3),
        PointPrompt("r", [], [0.0, 0.0, 1e300, 1e300], True, 3),
        PointPrompt("r", [Point(0.0, 0.0, 1), Point(1e9, 1e9, 1)], None, True, 3),
    ], ids=["box+-1e308", "two-points-1e308", "points+-1e308", "point-1e300",
            "box-0..1e300", "points-0-and-1e9"])
    def test_huge_but_finite_coordinates(self, stub, image_data, prompt):
        enc = stub.encode_image(image_data)
        self._check(stub.prompt_points(enc, prompt), image_data.image_id)

    @pytest.mark.parametrize("size", [(16, 16), (64, 32), (16, 1008)])
    def test_a_lone_negative_click_returns_no_empty_mask(self, stub, size):
        w, h = size
        img = ImageData("b" * 32, w, h, bytes(w * h * 3))
        enc = stub.encode_image(img)
        for pts in ([Point(w / 2, h / 2, 0)], [Point(-5.0, -5.0, 1)],
                    [Point(w + 3.0, h + 3.0, 1)]):
            self._check(stub.prompt_points(enc, PointPrompt("r", pts, None, True, 3)),
                        img.image_id)

    def test_on_canvas_prompts_are_byte_identical_to_before(self, stub, make_rgb,
                                                            monkeypatch):
        """Guard: clamping to a margin around the canvas leaves every on-canvas
        prompt's seed, and so its frame, exactly as it was."""
        # The digests were recorded under API 1.1, and every frame header
        # carries the API version; pin it so only the masks are compared.
        monkeypatch.setattr(engine_base, "API_VERSION", "1.1")
        expected = {
            (64, 48): "0d9ab8ea9c5d37891b7ea47f879354fc73a492a0cd58eb0cf6f2e42fb82b6c3d",
            (1008, 672): "2fd0a8a7341ad92a630a6704eae2a362f6fb48e6675ba9b30cef29840b892ef4",
        }
        for (w, h), digest in expected.items():
            img = ImageData("a" * 32, w, h, make_rgb(w, h, seed=1))
            enc = stub.encode_image(img)
            frames = []
            for pp in (PointPrompt("r", [Point(w / 2, h / 2, 1)], None, True, 3),
                       PointPrompt("r", [Point(w / 3, h / 3, 1),
                                         Point(w / 3 + 3, h / 3 + 2, 0)], None, True, 3),
                       PointPrompt("r", [], [1.0, 2.0, w - 3.0, h - 5.0], True, 3),
                       PointPrompt("r", [Point(0.0, 0.0, 1), Point(w - 1.0, h - 1.0, 1)],
                                   None, False, 1)):
                frames.append(stub.prompt_points(enc, pp).to_frame("j", "r", img.image_id))
            for text in ("cat", "yellow school bus"):
                frames.append(stub.prompt_text(enc, TextPrompt("r", text, 0.0, 256))
                              .to_frame("j", "r", img.image_id))
            assert hashlib.sha256(b"".join(frames)).hexdigest() == digest, (w, h)


# --------------------------------------------------------------------------- #
# masks.py: the numpy and pure-Python paths give the same bytes
# --------------------------------------------------------------------------- #
@pytest.fixture
def numpy_module():
    return pytest.importorskip("numpy")


def _both(monkeypatch, np, fn):
    monkeypatch.setattr(masks, "_numpy_module", np)
    with_np = fn()
    monkeypatch.setattr(masks, "_numpy_module", None)
    try:
        return with_np, fn()
    finally:
        monkeypatch.setattr(masks, "_numpy_module", np)


class TestMasksParity:
    def test_u8_infinities_quantise_the_same_on_both_paths(self, monkeypatch, numpy_module):
        np = numpy_module
        values = [float("inf"), float("-inf"), float("nan"), 1e300, -1e300, 254.5]
        monkeypatch.setattr(masks, "_numpy_module", np)
        with_np = masks.quantise_u8(np.array([values]), kind="u8")[0]
        monkeypatch.setattr(masks, "_numpy_module", None)
        without_np = masks.quantise_u8(values, 6, 1, kind="u8")[0]
        assert list(with_np) == [255, 0, 0, 255, 0, 255]
        assert list(without_np) == list(with_np)

    def test_uint8_input_is_already_quantised(self, monkeypatch, numpy_module):
        np = numpy_module
        monkeypatch.setattr(masks, "_numpy_module", np)
        assert masks.quantise_u8(np.array([[0, 1]], dtype=np.uint8))[0] == b"\x00\x01"
        assert masks.quantise_u8(b"\x00\x01", 2, 1)[0] == b"\x00\x01"
        assert masks.quantise_u8(array("B", [0, 1]), 2, 1)[0] == b"\x00\x01"
        monkeypatch.setattr(masks, "_numpy_module", None)
        assert masks.quantise_u8(array("B", [0, 1]), 2, 1)[0] == b"\x00\x01"
        # Integers of any other type still follow the value rules.
        assert masks.quantise_u8([0, 1], 2, 1)[0] == b"\x00\xff"

    def test_resampling_is_byte_identical(self, monkeypatch, numpy_module):
        rnd = random.Random(7)
        mismatched = []
        for trial in range(600):
            sw, sh, dw, dh = (rnd.randint(1, 14) for _ in range(4))
            ch = rnd.choice([1, 3])
            buf = bytes(rnd.randrange(256) for _ in range(sw * sh * ch))
            a, b = _both(monkeypatch, numpy_module,
                         lambda: masks._resample_planar(buf, sw, sh, dw, dh, ch))
            if a != b:
                mismatched.append((trial, sw, sh, dw, dh, ch))
        assert mismatched == []

    def test_real_sized_downscale_is_byte_identical(self, monkeypatch, numpy_module):
        rnd = random.Random(3)
        sw, sh = 61, 47
        buf = bytes(rnd.randrange(256) for _ in range(sw * sh * 3))
        for dw, dh in ((16, 23), (40, 31), (90, 70)):
            a, b = _both(monkeypatch, numpy_module,
                         lambda: masks._resample_planar(buf, sw, sh, dw, dh, 3))
            assert a == b, (dw, dh)


# --------------------------------------------------------------------------- #
# what API.md says about the engines
# --------------------------------------------------------------------------- #
def _api_section(number):
    import sam3gimpd

    text = (pathlib.Path(sam3gimpd.__file__).resolve().parent.parent
            / "API.md").read_text(encoding="utf-8")
    start = text.index("\n## %d. " % number)
    return text[start:text.index("\n## %d. " % (number + 1), start)]


class TestStubContract:
    def test_section_14_gives_the_stub_s_capabilities(self):
        listed = json.dumps(StubEngine(latency_scale=0.0).describe().capabilities)
        assert "`capabilities: %s`" % listed in _api_section(14)


class TestRoundingContract:
    def _section_9(self):
        return _api_section(9)

    def test_section_9_defines_round_as_floor_v_plus_half(self):
        assert "floor(v + 0.5)" in self._section_9()

    def test_the_reference_rounds_exact_halves_up(self):
        """Guard: the daemon's reference already does what §9 now says.
        1 * 2.5 = 2.5 and 3 * 2.5 = 7.5: half-up gives 3 and 8, Python's
        round() gives 2 and 8."""
        got = masks.source_rect_for_bbox(BBox(1, 1, 3, 3), CanvasTransform(1.0, 1.0),
                                         Size(1008, 1008), Size(2520, 2520))
        assert got == (3, 3, 5, 5)


# --------------------------------------------------------------------------- #
# weight-loading hardening
# --------------------------------------------------------------------------- #
class TestWeightLoadingHardening:
    def test_the_model_is_loaded_from_safetensors_only(self, clean_env, fake_transformers):
        fake = fake_transformers()
        mgr = modelmgr.ModelManager(device="cpu", dtype="float32", configure_hf=False,
                                    local_files_only=True)
        mgr._load_locked("pcs", "float32")
        model_call, processor_call = fake.calls
        assert model_call[2].get("use_safetensors") is True
        assert "use_safetensors" not in processor_call[2]

    def test_a_half_whose_weights_are_missing_is_refused(self, clean_env, monkeypatch,
                                                         fake_transformers):
        """A folder converted from the detector alone has no tracker weights.
        transformers fills those with random values and only warns."""
        local = _checkpoint(clean_env.tmp / "detector-only")
        monkeypatch.setenv(modelmgr.ENV_WEIGHTS_DIR, str(local))
        names = ["mask_decoder.weight_%03d" % n for n in range(147)]
        fake_transformers(missing={"Sam3TrackerModel": names})
        mgr = modelmgr.ModelManager(device="cpu", dtype="float32", configure_hf=False)
        with pytest.raises(ApiError) as info:
            mgr.load("pvs")
        error = info.value
        assert error.code == ErrorCode.MODEL_LOAD_FAILED
        assert "point and box prompts" in error.message and str(local) in error.message
        assert error.detail["missing_count"] == 147
        assert error.detail["missing_keys"] == names[:8]
        assert "147" in mgr.describe()["last_error"]
        mgr.load("pcs")
        assert mgr.loaded() == ["pcs"], "text prompts need only the detector"

    def test_a_bin_only_folder_gets_a_clear_reason(self, clean_env, monkeypatch):
        legacy = _checkpoint(clean_env.tmp / "legacy-ckpt", safetensors=False,
                             bin_weights=True)
        monkeypatch.setenv(modelmgr.ENV_WEIGHTS_DIR, str(legacy))
        assert modelmgr.weights_available() is False
        probe = modelmgr.TorchProbe(available=True, transformers_available=True,
                                    torchvision_available=True)
        ok, reason = modelmgr.ModelManager(configure_hf=False)._availability(probe)
        assert ok is False
        assert ".bin" in reason and "safetensors" in reason and str(legacy) in reason

    @pytest.mark.parametrize("source,reason", [
        (None, "ModuleNotFoundError"),
        ("raise RuntimeError('operator torchvision::nms does not exist')", "torchvision::nms"),
    ], ids=["missing", "built-for-another-torch"])
    def test_an_unusable_torchvision_is_reported_before_a_load(
            self, clean_env, monkeypatch, fake_transformers, source, reason):
        """Both SAM 3 processors need it, and only fail once the model is read."""
        monkeypatch.setenv(modelmgr.ENV_WEIGHTS_DIR, str(_checkpoint(clean_env.tmp / "ckpt")))
        fake = fake_transformers()
        fake.module.__spec__ = importlib.machinery.ModuleSpec("transformers", None)
        if source is None:
            monkeypatch.setitem(sys.modules, "torchvision", None)
        else:
            (clean_env.tmp / "site").mkdir()
            (clean_env.tmp / "site" / "torchvision.py").write_text(source)
            monkeypatch.delitem(sys.modules, "torchvision", raising=False)
            monkeypatch.syspath_prepend(str(clean_env.tmp / "site"))
        probe = modelmgr.probe_torch(refresh=True)
        assert probe.available and probe.transformers_available
        assert probe.to_dict()["torchvision_available"] is False
        mgr = modelmgr.ModelManager(device="cpu", configure_hf=False)
        with pytest.raises(ApiError) as info:
            mgr.load("pcs")
        assert info.value.code == ErrorCode.ENGINE_UNAVAILABLE
        assert "torchvision" in info.value.message and reason in info.value.message
        assert fake.calls == []
        assert mgr.describe()["unavailable_reason"] == info.value.message

    def test_hf_endpoint_is_reported_and_logged(self, clean_env, monkeypatch, caplog):
        mgr = modelmgr.ModelManager(configure_hf=False)
        assert mgr.describe()["hf_endpoint"] is None
        monkeypatch.setenv("HF_ENDPOINT", "https://hub.mirror.invalid")
        with caplog.at_level(logging.WARNING, logger="sam3gimpd.modelmgr"):
            mgr = modelmgr.ModelManager(configure_hf=False)
        assert mgr.describe()["hf_endpoint"] == "https://hub.mirror.invalid"
        assert any("HF_ENDPOINT" in r.getMessage() and "hub.mirror.invalid" in r.getMessage()
                   for r in caplog.records)
        assert TorchEngine(manager=mgr).describe().detail["hf_endpoint"] == \
            "https://hub.mirror.invalid"


# --------------------------------------------------------------------------- #
# the dtype policy reads the selected CUDA device, not device 0
# --------------------------------------------------------------------------- #
class TestSelectedCudaDevice:
    @pytest.fixture
    def two_gpus(self, monkeypatch, clean_env):
        """A Turing card at index 0 and an Ampere card at index 1."""
        names = ["NVIDIA GeForce RTX 2080 Ti", "NVIDIA RTX A4000"]
        caps = [(7, 5), (8, 6)]
        cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_name=lambda index=0: names[index],
            get_device_capability=lambda index=0: caps[index],
            is_bf16_supported=lambda: True,
            mem_get_info=lambda index=None: [(1, 11), (2, 16)][index or 0],
            memory_reserved=lambda index=None: [100, 200][index or 0],
            memory_allocated=lambda index=None: [10, 20][index or 0])
        torch = types.ModuleType("torch")
        torch.__version__ = "0.0-fake"
        torch.version = types.SimpleNamespace(hip=None)
        torch.cuda = cuda
        torch.backends = types.SimpleNamespace(mps=None)
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setattr(modelmgr, "_PROBE", None)
        return modelmgr.probe_torch(refresh=True)

    def test_the_selected_device_decides_bf16(self, two_gpus):
        probe = two_gpus
        assert modelmgr.select_dtype("cuda:1", "auto", probe) == "bfloat16"
        assert modelmgr.select_dtype("cuda:0", "auto", probe) == "float16"
        assert modelmgr.select_dtype("cuda", "auto", probe) == "float16"

    def test_the_manager_reports_the_selected_device(self, two_gpus):
        mgr = modelmgr.ModelManager(device="cuda:1", configure_hf=False)
        assert mgr.dtype == "bfloat16"
        info = mgr.describe()
        assert info["cuda_capability"] == [8, 6]
        assert info["cuda_device_name"] == "NVIDIA RTX A4000"

    @pytest.mark.parametrize("device,expected", [
        ("cuda:1", (2, 16, 200, 20)), ("cuda:0", (1, 11, 100, 10)), ("cuda", (1, 11, 100, 10)),
    ])
    def test_memory_is_the_selected_device_s(self, two_gpus, device, expected):
        memory = modelmgr.ModelManager(device=device, configure_hf=False).memory()
        assert tuple(memory[key] for key in ("vram_free", "vram_total", "vram_reserved",
                                             "vram_allocated")) == expected


# --------------------------------------------------------------------------- #
# PCS accepts every mask shape the shared converters accept
# --------------------------------------------------------------------------- #
class _BatchAxisProcessor(TE._FakeSam3Processor):
    """Post-processing that keeps the batch axis: masks shaped (1, N, H, W)."""

    def post_process_instance_segmentation(self, *args, **kw):
        results = super().post_process_instance_segmentation(*args, **kw)
        for result in results:
            result["masks"] = result["masks"][None]
        return results


class _SingleMaskProcessor(TE._FakeSam3Processor):
    """Post-processing that returns one kept mask as (H, W)."""

    def post_process_instance_segmentation(self, *args, **kw):
        results = super().post_process_instance_segmentation(*args, **kw)
        for result in results:
            assert result["masks"].shape[0] == 1
            result["masks"] = result["masks"][0]
        return results


class TestPcsMaskShapes:
    def _run(self, fake_torch, image_data, processor, threshold):
        engine, _loads, _models = _engine(fake_torch, pcs_processor=processor)
        enc = engine.encode_image(image_data)
        result = engine.prompt_text(enc, TextPrompt(request_id="r", text="cat",
                                                    score_threshold=threshold,
                                                    max_instances=64))
        return [(i.score, i.bbox.to_list()) for i in result.instances]

    def test_a_batch_axis_does_not_drop_instances(self, fake_torch, image_data):
        plain = self._run(fake_torch, image_data, TE._FakeSam3Processor, 0.0)
        batched = self._run(fake_torch, image_data, _BatchAxisProcessor, 0.0)
        assert len(plain) > 1
        assert [s for s, _ in batched] == [s for s, _ in plain]

    def test_a_single_2d_mask_is_not_read_as_rows(self, fake_torch, image_data):
        plain = self._run(fake_torch, image_data, TE._FakeSam3Processor, 0.9)
        single = self._run(fake_torch, image_data, _SingleMaskProcessor, 0.9)
        assert len(plain) == 1
        assert [s for s, _ in single] == [s for s, _ in plain]
