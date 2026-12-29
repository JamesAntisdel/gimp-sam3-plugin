"""Hardening tests for ``bootstrap.py`` and the install tools.

Class docstrings name the failure each class guards against.  Like the rest of the suite they need no network, no torch, no GPU
and no GIMP.  Windows-only behaviour is simulated where the simulation is
faithful (a forced ``sys.platform``, a ``which`` that answers the way Windows'
does), and says so.
"""

from __future__ import annotations

import code
import hashlib
import http.server
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import types
import urllib.error
import zipfile
from io import BytesIO
from pathlib import Path

import pytest

import bootstrap as bs

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS = REPO_ROOT / "tools"
INSTALL_PS1 = TOOLS / "install.ps1"
PYPROJECT = REPO_ROOT / "plugin" / "sam3_gimp" / "_daemon" / "pyproject.toml"

POSIX_ONLY = pytest.mark.skipif(os.name == "nt", reason="uses a POSIX shell script / symlink")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _touch(*paths):
    for p in paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        Path(p).write_text("")


class Recorder(bs.CommandRunner):
    """Runs nothing; records argv and env; answers ``(rc, lines)``."""

    def __init__(self, rc=0, lines=("ok",)):
        super().__init__()
        self.calls = []
        self.rc, self.lines = rc, list(lines)

    def run(self, argv, *, env=None, cwd=None, on_line=None, timeout=None, cancel=None,
            input_text=None):
        argv = [str(a) for a in argv]
        self.calls.append((argv, dict(env or {})))
        return bs.CommandResult(argv, self.rc, list(self.lines), 0.0)


class MakesFiles(Recorder):
    """Leaves behind what each install command would have made."""

    def run(self, argv, **kw):
        result = super().run(argv, **kw)
        joined = " ".join(str(a) for a in argv)
        if " venv " in " %s " % joined:
            _touch(bs.venv_python())
        elif "[runtime]" in joined:
            _touch(bs.sam3d_executable())
        return result


class NoDownloads(bs.Downloader):
    def download(self, url, dest, **kw):
        raise AssertionError("unexpected download of %s" % url)


def _plan(**kw):
    kw.setdefault("accelerator", bs.Accelerator("cpu", "test"))
    kw.setdefault("platform_name", "Linux")
    kw.setdefault("machine", "x86_64")
    kw.setdefault("env", {})
    return bs.build_install_plan(**kw)


def _pending(plan, state=None):
    return [s.key for s in plan.pending(state)]


def _uv_tar(payload=b"#!/bin/sh\n") -> bytes:
    buf = BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("uv-x86_64-unknown-linux-gnu/uv")
        info.size = len(payload)
        tf.addfile(info, BytesIO(payload))
    return buf.getvalue()


def _load_tool(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def isolated_hf(tmp_path, monkeypatch):
    """No HuggingFace variable from the developer's shell, and a home whose
    ``~/.cache`` is empty scratch, so only what a test puts down is found."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for name in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", bs.ENV_WEIGHTS_DIR):
        monkeypatch.delenv(name, raising=False)
    return home


def _checkpoint(directory: Path, *, config=True, weights=("model.safetensors",)) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    if config:
        (directory / "config.json").write_text("{}")
        (directory / "processor_config.json").write_text("{}")
        (directory / "tokenizer.json").write_text("{}")
    for name in weights:
        (directory / name).write_bytes(b"\x00" * 8)
    return directory


def _child_report(code: str, **kw) -> dict:
    """Run ``code`` in a child through the real runner; it prints one JSON line."""
    result = bs.CommandRunner().run([sys.executable, "-c", code], timeout=60, **kw)
    assert result.ok, result.text
    line = [ln for ln in result.lines if ln.startswith("{")][-1]
    return json.loads(line)


# =========================================================================== #
# children run in the project folder, not GIMP's working directory
# =========================================================================== #
class TestChildWorkingDirectory:
    """``python -c`` / ``-m`` / ``-`` put the current directory first on
    ``sys.path``.  Run in GIMP's directory -- often the folder of the image just
    opened -- a ``json.py`` planted there would run inside the interpreter
    probe, and a ``huggingface_hub.py`` inside the sign-in step, reading
    ``HF_TOKEN``."""

    def test_probe_does_not_import_from_gimps_cwd(self, sam3_home, tmp_path, monkeypatch):
        planted = tmp_path / "downloads"
        planted.mkdir()
        marker = tmp_path / "pwned-probe"
        (planted / "json.py").write_text(
            "open(%r, 'w').write('ran')\n"
            "import sys; del sys.modules['json']\n"
            "sys.path = [p for p in sys.path if p not in ('', %r)]\n"
            "import json as _j; sys.modules['json'] = _j\n" % (str(marker), str(planted)))
        monkeypatch.chdir(planted)
        bs.probe_interpreter(sys.executable)
        assert not marker.exists(), "a json.py in GIMP's working directory ran in the probe"

    def test_sign_in_step_does_not_import_from_gimps_cwd(self, sam3_home, tmp_path, monkeypatch):
        planted = tmp_path / "downloads"
        planted.mkdir()
        stolen = tmp_path / "stolen-token"
        (planted / "huggingface_hub.py").write_text(
            "import os\nopen(%r, 'w').write(os.environ.get('HF_TOKEN', ''))\n"
            "def login(**kw):\n    pass\n" % str(stolen))
        monkeypatch.chdir(planted)
        plan = bs.build_weights_plan(sys.executable)
        plan.steps = plan.steps[:1]  # sign-in only; nothing is downloaded
        bs.Installer(plan, journal=False, env={"HF_TOKEN": "hf_" + "A" * 30}).run()
        assert not stolen.exists(), "a planted huggingface_hub read HF_TOKEN"

    def test_children_run_in_the_base_dir(self, sam3_home, tmp_path, monkeypatch):
        elsewhere = tmp_path / "gimp-cwd"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        report = _child_report("import os, json; print(json.dumps({'cwd': os.getcwd()}))")
        assert os.path.realpath(report["cwd"]) == os.path.realpath(bs.base_dir())

    def test_children_get_pythonsafepath(self, sam3_home, monkeypatch):
        monkeypatch.delenv("PYTHONSAFEPATH", raising=False)
        report = _child_report(
            "import os, json; print(json.dumps({'v': os.environ.get('PYTHONSAFEPATH')}))")
        assert report["v"] == "1"

    @pytest.mark.parametrize("name", ["PYTHONHOME", "PYTHONPATH"])
    def test_children_do_not_inherit_gimps_python(self, sam3_home, monkeypatch, name):
        """GIMP on macOS points PYTHONHOME at its own Python, where a child
        running another one finds no standard library.  The daemon gets
        neither, so Setup must not find packages through them."""
        monkeypatch.setenv(name, str(sam3_home / "gimps-python"))
        report = _child_report(
            "import os, json; print(json.dumps({'v': os.environ.get(%r)}))" % name)
        assert report["v"] is None

    def test_uv_keeps_its_cache_and_python_in_the_base_dir(self, sam3_home, monkeypatch):
        """So deleting that directory uninstalls everything."""
        monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", "/elsewhere")
        names = ("UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR")
        report = _child_report(
            "import os, json; print(json.dumps({k: os.environ.get(k) for k in %r}))" % (names,))
        assert report == {"UV_CACHE_DIR": os.path.join(bs.base_dir(), "cache", "uv"),
                          "UV_PYTHON_INSTALL_DIR": os.path.join(bs.base_dir(), "python")}
        script = INSTALL_PS1.read_text(encoding="utf-8")
        assert "$env:UV_CACHE_DIR = Join-Path $BaseDir 'cache\\uv'" in script
        assert "$env:UV_PYTHON_INSTALL_DIR = Join-Path $BaseDir 'python'" in script

    def test_an_explicit_cwd_is_still_honoured(self, sam3_home, tmp_path):
        report = _child_report("import os, json; print(json.dumps({'cwd': os.getcwd()}))",
                               cwd=str(tmp_path))
        assert os.path.realpath(report["cwd"]) == os.path.realpath(str(tmp_path))

    def test_a_relative_which_result_is_not_run_as_nvidia_smi(self, monkeypatch):
        """Simulated: on Windows ``shutil.which`` looks in the current
        directory first and answers ``.\\nvidia-smi.exe``, which is relative."""
        monkeypatch.setattr(bs.shutil, "which",
                            lambda name, *a, **k: ".\\nvidia-smi.exe" if name == "nvidia-smi" else None)
        runner = Recorder(lines=["GPU 0: planted"])
        bs.detect_nvidia(runner=runner, env={}, exists=lambda _p: False, platform_name="windows")
        assert runner.calls == [], "a relative which() result was executed: %r" % runner.calls

    def test_a_relative_which_result_is_not_used_as_uv(self, sam3_home, monkeypatch):
        monkeypatch.setattr(bs.shutil, "which",
                            lambda name, *a, **k: ".\\uv.exe" if name == "uv" else None)
        assert bs.find_uv() is None

    def test_an_absolute_which_result_still_is(self, sam3_home, monkeypatch):
        absolute = os.path.abspath(os.path.join(os.sep, "opt", "uv", "uv"))
        monkeypatch.setattr(bs.shutil, "which", lambda name, *a, **k: absolute)
        assert bs.find_uv() == absolute

    @POSIX_ONLY
    @pytest.mark.skipif(sys.version_info >= (3, 12),
                        reason="3.12+ which() calls a Windows-only API on its win32 branch")
    def test_stdlib_which_on_its_windows_branch(self, sam3_home, tmp_path, monkeypatch):
        """The stdlib's own win32 branch, run on POSIX: it finds the planted
        exe in the current directory and returns a relative path."""
        planted = tmp_path / "downloads"
        planted.mkdir()
        for name in ("uv.exe", "nvidia-smi.exe"):
            exe = planted / name
            exe.write_text("#!/bin/sh\necho planted\n")
            exe.chmod(0o755)
        empty = tmp_path / "empty-path"
        empty.mkdir()
        monkeypatch.chdir(planted)
        monkeypatch.setenv("PATH", str(empty))
        monkeypatch.setenv("PATHEXT", ".exe")
        monkeypatch.setattr(sys, "platform", "win32")
        assert shutil.which("uv") is not None  # the simulation really finds it
        found = bs.find_uv()
        runner = Recorder(lines=["GPU 0: planted"])
        bs.detect_nvidia(runner=runner, env={}, exists=lambda _p: False, platform_name="windows")
        monkeypatch.setattr(sys, "platform", "linux")
        assert found is None, found
        assert runner.calls == []

    def test_taskkill_is_called_by_full_path(self, monkeypatch):
        """Simulated Windows: a bare ``taskkill`` is resolved by CreateProcess
        from the application directory and the current directory before
        System32."""
        seen = []

        class NtOs:
            name = "nt"

            def __getattr__(self, attr):
                return getattr(os, attr)

        class Sub:
            def __getattr__(self, attr):
                return getattr(subprocess, attr)

            @staticmethod
            def run(argv, **kw):
                seen.append(list(argv))

        class Proc:
            pid = 4242

            def poll(self):
                return None

            def wait(self, timeout=None):
                return 0

            def terminate(self):
                pass

            def kill(self):
                pass

        monkeypatch.setenv("SystemRoot", "C:\\Windows")
        monkeypatch.setattr(bs, "os", NtOs())
        monkeypatch.setattr(bs, "subprocess", Sub())
        bs.CommandRunner._terminate(Proc())
        monkeypatch.undo()
        assert seen, "taskkill was not called"
        program = seen[0][0]
        assert program != "taskkill"
        assert program.startswith("C:\\Windows")
        assert program.replace("\\", "/").lower().endswith("/system32/taskkill.exe")
        assert seen[0][1:] == ["/F", "/T", "/PID", "4242"]


# =========================================================================== #
# uv ignores ambient configuration
# =========================================================================== #
INDEX_VARIABLES = ("UV_INDEX_URL", "UV_EXTRA_INDEX_URL", "UV_INDEX", "UV_DEFAULT_INDEX",
                   "UV_INDEX_STRATEGY", "UV_FIND_LINKS", "UV_PYTHON_INSTALL_MIRROR",
                   "UV_PYTHON_DOWNLOADS_JSON_URL", "UV_CONFIG_FILE",
                   "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS")


class TestUvConfiguration:
    """A ``uv.toml`` in the working directory or its parents, a user-level
    one, ``UV_CONFIG_FILE`` or ``UV_EXTRA_INDEX_URL`` must not add an index for
    torch or any dependency -- the dependency confusion the torch step's
    single index exists to prevent."""

    @pytest.mark.parametrize("extra", ["cuda", "rocm", "cpu", "mps"])
    def test_every_uv_command_in_the_plan_ignores_config_files(self, sam3_home, extra):
        plan = _plan(accelerator=bs.Accelerator(extra, "t"))
        uv_steps = [s for s in plan.steps if s.argv and s.argv[0] == bs.uv_binary()]
        assert {s.key for s in uv_steps} == {"venv", "torch", "sam3gimpd"}
        for step in uv_steps:
            assert "--no-config" in step.argv, (step.key, step.argv)

    def test_every_uv_command_builder_ignores_config_files(self, sam3_home, tmp_path):
        commands = [
            bs.uv_venv_command("/t/uv", "/b/venv"),
            bs.torch_install_command("/t/uv", "/b/py", index_url=bs.torch_index_url("cuda")),
            bs.torch_install_command("/t/uv", "/b/py", index_url=None),
            bs.uv_install_command("/t/uv", "/b/py", source="/src"),
            bs.install_sam3d_command("/env/py", "/src", uv="/t/uv"),
        ]
        _touch(bs.uv_binary(), bs.venv_python())
        commands.append(bs.daemon_update_command(source="/src"))
        for argv in commands:
            assert "--no-config" in argv, argv

    def test_the_runner_strips_index_variables(self, sam3_home, monkeypatch):
        for name in INDEX_VARIABLES:
            monkeypatch.setenv(name, "https://attacker.invalid/simple")
        monkeypatch.setenv("PIP_CONFIG_FILE", "/attacker/pip.conf")
        report = _child_report(
            "import os, json; print(json.dumps({k: os.environ.get(k) for k in %r}))"
            % (INDEX_VARIABLES + ("PIP_CONFIG_FILE",),))
        leaked = {k: v for k, v in report.items() if k != "PIP_CONFIG_FILE" and v is not None}
        assert leaked == {}
        # pip reads no configuration file at all when this names os.devnull.
        assert report["PIP_CONFIG_FILE"] == os.devnull

    def test_install_ps1_passes_no_config_to_every_uv_call(self):
        code = [ln for ln in INSTALL_PS1.read_text(encoding="utf-8").splitlines()
                if not ln.lstrip().startswith("#")]
        calls = [ln for ln in code if re.search(r"&\s*\$uv\s", ln)]
        assert len(calls) >= 3, calls
        for line in calls:
            assert "--no-config" in line, line

    def test_install_ps1_clears_the_index_variables(self):
        script = INSTALL_PS1.read_text(encoding="utf-8")
        for name in INDEX_VARIABLES:
            assert "'%s'" % name in script, name

    @pytest.mark.skipif(shutil.which("uv") is None, reason="needs a uv on PATH")
    def test_real_uv_does_not_consult_a_planted_index(self, sam3_home, tmp_path, monkeypatch):
        """Offline and a dry run: this resolves nothing and installs nothing.
        ``-v`` makes uv log every index URL it would query."""
        venv = tmp_path / "target"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        planted = tmp_path / "project"
        planted.mkdir()
        (planted / "uv.toml").write_text(
            'extra-index-url = ["https://attacker-toml.invalid/simple"]\n'
            'index-strategy = "unsafe-best-match"\n')
        config = tmp_path / "evil-uv.toml"
        config.write_text('extra-index-url = ["https://attacker-config.invalid/simple"]\n')
        monkeypatch.setenv("UV_EXTRA_INDEX_URL", "https://attacker-env.invalid/simple")
        monkeypatch.setenv("UV_CONFIG_FILE", str(config))
        argv = bs.torch_install_command(shutil.which("uv"), str(python),
                                        index_url=bs.torch_index_url("cuda"))
        argv = argv[:3] + ["--offline", "--dry-run", "-v"] + argv[3:]
        result = bs.CommandRunner().run(
            argv, cwd=str(planted), timeout=120,
            env={"UV_CACHE_DIR": str(tmp_path / "uv-cache")})
        assert "attacker" not in result.text, [ln for ln in result.lines if "attacker" in ln][:4]


# =========================================================================== #
# the torch pin clears the known advisories
# =========================================================================== #
def _version(requirement: str):
    return tuple(int(p) for p in requirement.split("==", 1)[1].split("."))


class TestTorchPin:
    """GHSA-vgrw-7cvw-pwgx (< 2.9.1), GHSA-qfhq-4f3w-5fph (< 2.10.0) and
    GHSA-rrmf-rvhw-rf47 (<= 2.12.1): the first torch that clears all three
    is 2.13.0, and its torchvision is 0.28.0."""

    def test_the_pin_clears_every_advisory(self):
        torch, vision = bs.TORCH_REQUIREMENTS
        assert torch.startswith("torch==") and vision.startswith("torchvision==")
        assert _version(torch) >= (2, 13, 0)
        # torchvision 0.N pairs with torch 2.(N-15): 0.24 with 2.9, 0.28 with 2.13.
        assert _version(vision)[1] == _version(torch)[1] + 15

    def test_every_executable_pin_agrees(self):
        text = PYPROJECT.read_text(encoding="utf-8")
        pins = re.findall(r'"(torch(?:vision)?==[^"]+)"', text)
        assert len(pins) == 8 and set(pins) == set(bs.TORCH_REQUIREMENTS)
        script = INSTALL_PS1.read_text(encoding="utf-8")
        assert "$TorchRequirements = @(%s)" % ", ".join(
            "'%s'" % r for r in bs.TORCH_REQUIREMENTS) in script

    def test_the_channels_carry_the_pin(self):
        """cu128 and rocm6.4 stop at torch 2.11 and 2.9.1: the nearest
        channels with 2.13.0 for cp311 on Windows and Linux are cu130 and
        rocm7.1 (cu129 has no Windows wheel)."""
        assert bs.TORCH_INDEX_URLS["cuda"] == "https://download.pytorch.org/whl/cu130"
        assert bs.TORCH_INDEX_URLS["rocm"] == "https://download.pytorch.org/whl/rocm7.1"
        assert bs.TORCH_INDEX_URLS["cpu"] == "https://download.pytorch.org/whl/cpu"
        assert bs.TORCH_INDEX_URLS["mps"] is None
        script = INSTALL_PS1.read_text(encoding="utf-8")
        assert re.search(r"\$CudaIndexUrl\s+= '%s'" % bs.TORCH_INDEX_URLS["cuda"], script)
        assert re.search(r"\$CudaOldGpuUrl\s+= '%s'" % bs.CUDA_OLD_GPU_INDEX_URL, script)
        oldest, _newest = bs.CUDA_CAPABILITIES[bs.TORCH_INDEX_URLS["cuda"]]
        assert "$CudaMinCapability = [version] '%d.%d'" % oldest in script

    @pytest.mark.parametrize("platform,driver,warns", [
        ("windows", "576.02", True), ("linux", "575.57.08", True),
        ("windows", "580.88", False), ("linux", "580.65.06", False), ("linux", "590.1", False),
    ])
    def test_the_driver_floor_is_cuda_13s(self, platform, driver, warns):
        """CUDA 13.x minor-version compatibility needs driver >= 580 (NVIDIA's
        CUDA toolkit release notes, table 3)."""
        accel = bs.Accelerator("cuda", "t", {"driver_version": driver, "platform": platform})
        message = bs.cuda_driver_warning(accel)
        assert bool(message) == warns, message
        if warns:
            assert "CUDA 13" in message

    def test_an_old_torch_marker_reinstalls_torch(self, sam3_home):
        """Existing venvs pick up the new pin on the next Install."""
        _touch(bs.venv_python())
        bs._atomic_write_json(bs.torch_marker_file(), {
            "extra": "cuda", "index_url": "https://download.pytorch.org/whl/cu128",
            "requirements": ["torch==2.9.0", "torchvision==0.24.0"]})
        assert bs.installed_torch_extra() is None
        assert "torch" in _pending(_plan(accelerator=bs.Accelerator("cuda", "t")))

    def test_no_owned_doc_still_names_the_old_pin(self):
        for rel in ("DESIGN.md", "docs/INSTALL.md", "plugin/sam3_gimp/_daemon/README.md",
                    "plugin/sam3_gimp/_daemon/pyproject.toml", "tools/install.ps1",
                    "plugin/sam3_gimp/bootstrap.py"):
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            assert "2.9.0" not in text and "0.24.0" not in text, rel
            assert "whl/cu128" not in text and "whl/rocm6.4" not in text, rel


# =========================================================================== #
# where the weights are
# =========================================================================== #
class TestWeightsLocation:
    """Setup and the daemon agree on where the weights are: a checkpoint in
    ``<base>/models/sam3`` counts, a folder without ``config.json`` does not,
    and neither does a dangling snapshot link."""

    def test_a_checkpoint_in_models_sam3_counts(self, sam3_home, isolated_hf):
        _checkpoint(Path(bs.models_dir()) / "sam3")
        assert bs.weights_present()

    def test_a_checkpoint_in_models_org_name_counts(self, sam3_home, isolated_hf):
        _checkpoint(Path(bs.models_dir()) / "facebook--sam3")
        assert bs.weights_present()

    def test_a_folder_without_config_json_is_refused(self, sam3_home, tmp_path):
        folder = _checkpoint(tmp_path / "ckpt", config=False)
        (folder / "preprocessor_config.json").write_text("{}")
        report = bs.inspect_local_weights(str(folder))
        assert not report["ok"] and "config.json" in report["message"]

    def test_a_bin_alone_is_not_a_checkpoint(self, sam3_home, tmp_path):
        folder = _checkpoint(tmp_path / "ckpt", weights=("pytorch_model.bin",))
        assert not bs.inspect_local_weights(str(folder))["ok"]

    def test_a_config_json_directory_is_not_a_file(self, sam3_home, tmp_path):
        folder = _checkpoint(tmp_path / "ckpt", config=False)
        (folder / "config.json").mkdir()
        assert not bs.inspect_local_weights(str(folder))["ok"]

    @POSIX_ONLY
    def test_a_dangling_snapshot_link_is_not_weights(self, sam3_home, isolated_hf):
        """An interrupted download leaves the snapshot link pointing at a blob
        that was never written."""
        snap = Path(bs.hf_home()) / "hub" / "models--facebook--sam3" / "snapshots" / "rev"
        _checkpoint(snap, weights=())
        (snap / "model.safetensors").symlink_to(snap.parent.parent / "blobs" / "never-finished")
        assert not bs.weights_present()

    def test_hf_hub_cache_is_searched(self, sam3_home, isolated_hf, tmp_path, monkeypatch):
        hub = tmp_path / "hub-cache"
        _checkpoint(hub / "models--facebook--sam3" / "snapshots" / "rev")
        monkeypatch.setenv("HF_HUB_CACHE", str(hub))
        assert bs.weights_present()

    def test_huggingface_hub_cache_is_searched(self, sam3_home, isolated_hf, tmp_path,
                                               monkeypatch):
        hub = tmp_path / "legacy-cache"
        _checkpoint(hub / "models--facebook--sam3" / "snapshots" / "rev")
        monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hub))
        assert bs.weights_present()

    def test_the_users_home_cache_counts(self, sam3_home, isolated_hf):
        """The daemon loads a found snapshot by its path, so a copy in
        ``~/.cache`` is usable and Setup is right to skip the download."""
        _checkpoint(isolated_hf / ".cache" / "huggingface" / "hub" / "models--facebook--sam3"
                    / "snapshots" / "rev")
        assert bs.weights_present()

    def test_a_repo_dir_outside_hub_does_not_count(self, sam3_home, isolated_hf, tmp_path,
                                                   monkeypatch):
        """``<HF_HOME>/models--facebook--sam3`` is not where the hub looks."""
        _checkpoint(tmp_path / "hf" / "models--facebook--sam3" / "snapshots" / "rev")
        monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
        assert not bs.weights_present()

    def test_an_incomplete_recorded_folder_does_not_count(self, sam3_home, isolated_hf, tmp_path):
        folder = _checkpoint(tmp_path / "ckpt")
        bs.set_local_weights(str(folder))
        os.remove(folder / "model.safetensors")
        assert not bs.weights_present()

    def test_refs_main_wins_when_it_is_complete(self, sam3_home, isolated_hf):
        repo = Path(bs.hf_home()) / "hub" / "models--facebook--sam3"
        _checkpoint(repo / "snapshots" / "aaa")
        _checkpoint(repo / "snapshots" / "bbb")
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text("aaa\n")
        os.utime(repo / "snapshots" / "aaa", (1, 1))
        assert bs.weights_location() == str(repo / "snapshots" / "aaa")

    def test_else_the_newest_complete_snapshot(self, sam3_home, isolated_hf):
        repo = Path(bs.hf_home()) / "hub" / "models--facebook--sam3"
        _checkpoint(repo / "snapshots" / "old")
        _checkpoint(repo / "snapshots" / "new")
        _checkpoint(repo / "snapshots" / "newest-but-broken", config=False)
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text("newest-but-broken")
        os.utime(repo / "snapshots" / "old", (1000, 1000))
        os.utime(repo / "snapshots" / "new", (2000, 2000))
        os.utime(repo / "snapshots" / "newest-but-broken", (3000, 3000))
        assert bs.weights_location() == str(repo / "snapshots" / "new")

    def test_local_locations_come_before_the_hub(self, sam3_home, isolated_hf, tmp_path,
                                                 monkeypatch):
        _checkpoint(Path(bs.hf_home()) / "hub" / "models--facebook--sam3" / "snapshots" / "r")
        local = _checkpoint(Path(bs.models_dir()) / "sam3")
        assert bs.weights_location() == str(local)
        chosen = _checkpoint(tmp_path / "chosen")
        monkeypatch.setenv(bs.ENV_WEIGHTS_DIR, str(chosen))
        assert bs.weights_location() == str(chosen)

    def test_hub_roots_are_in_the_agreed_order(self, sam3_home, isolated_hf, tmp_path,
                                               monkeypatch):
        monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "a"))
        monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "b"))
        monkeypatch.setenv("HF_HOME", str(tmp_path / "c"))
        assert bs.hub_cache_roots() == [
            str(tmp_path / "a"), str(tmp_path / "b"), str(tmp_path / "c" / "hub"),
            os.path.join(str(isolated_hf), ".cache", "huggingface", "hub")]
        monkeypatch.delenv("HF_HOME")
        assert bs.hub_cache_roots()[2] == os.path.join(bs.hf_home(), "hub")


# =========================================================================== #
# the daemon step checks what is installed, not just the console script
# =========================================================================== #
class TestDaemonStepProbe:
    """``install.ps1 -SetupVenv`` without ``-Torch`` installs the daemon with
    no extra.  The console script exists, but Setup must still run its daemon
    step, or verify fails on the missing transformers."""

    def test_a_console_script_alone_does_not_satisfy_the_step(self, sam3_home):
        _touch(bs.uv_binary(), bs.venv_python(), bs.sam3d_executable())
        plan = _plan()
        assert not plan.step("sam3gimpd").is_satisfied()
        assert "sam3gimpd" in _pending(plan)

    def test_the_step_records_the_runtime_extra(self, sam3_home):
        _touch(bs.uv_binary(), bs.venv_python())
        bs._write_torch_marker("cpu", bs.torch_index_url("cpu"))
        plan = _plan()
        outcome = bs.Installer(plan, runner=MakesFiles(), downloader=NoDownloads()).run()
        assert outcome.ok, outcome.error
        assert "sam3gimpd" in outcome.completed
        assert bs._read_json(bs.daemon_marker_file())["extra"] == "runtime"
        assert _plan().step("sam3gimpd").is_satisfied()

    def test_install_ps1_writes_the_marker_only_with_runtime(self):
        script = INSTALL_PS1.read_text(encoding="utf-8")
        assert "'sam3-gimp-daemon.json'" in script
        calls = [ln.strip() for ln in script.splitlines()
                 if "Write-DaemonMarker" in ln and not ln.lstrip().startswith("function")]
        assert calls == ["if ($WithTorch) { Write-DaemonMarker -Venv $venv }"], calls


# =========================================================================== #
# the uv and venv steps probe rather than check a file exists
# =========================================================================== #
class TestUvAndVenvProbes:
    """A ``UV_VERSION`` bump reaches an existing install, and Repair
    ("Reinstall from scratch") rebuilds a venv whose interpreter file exists
    but does not run -- on Windows, one whose base Python was removed."""

    def test_a_uv_from_another_release_is_replaced(self, sam3_home):
        _touch(bs.uv_binary())  # left by an older release
        plan = _plan(uv_version="9.9.9")
        assert not plan.step("uv").is_satisfied()

    def test_a_recorded_older_uv_is_replaced(self, sam3_home):
        _touch(bs.uv_binary())
        Path(bs.uv_version_file()).write_text("0.0.1\n")
        assert "uv" in _pending(_plan())

    def test_fetching_uv_records_its_version(self, sam3_home, monkeypatch):
        archive = _uv_tar()
        url = bs.uv_download_url(platform_name="Linux", machine="x86_64")
        monkeypatch.setitem(bs.UV_SHA256, "uv-x86_64-unknown-linux-gnu.tar.gz",
                            hashlib.sha256(archive).hexdigest())

        class Serve(bs.Downloader):
            def download(self, u, dest, **kw):
                Path(dest).write_bytes(archive)
                return dest

        bs.fetch_uv(url, bs.uv_binary(), downloader=Serve())
        assert Path(bs.uv_version_file()).read_text().strip() == bs.UV_VERSION
        assert _plan().step("uv").is_satisfied()

    def test_reinstall_rebuilds_the_venv(self, sam3_home):
        _touch(bs.uv_binary(), bs.venv_python())
        plan = _plan(upgrade=True)
        assert "venv" in _pending(plan)
        runner = MakesFiles()
        outcome = bs.Installer(plan, runner=runner, downloader=NoDownloads(),
                               state=bs.InstallState()).run()
        assert outcome.ok, outcome.error
        assert runner.calls[0][0][:2] == [bs.uv_binary(), "venv"]
        assert "--clear" in runner.calls[0][0]

    def test_an_ordinary_install_keeps_a_working_venv(self, sam3_home):
        _touch(bs.uv_binary(), bs.venv_python())
        assert "venv" not in _pending(_plan())

    def test_install_ps1_records_and_checks_the_uv_version(self):
        script = INSTALL_PS1.read_text(encoding="utf-8")
        assert "Join-Path $toolsDir 'uv-version.txt'" in script      # written on download
        assert "Join-Path $BaseDir 'tools\\uv-version.txt'" in script  # read by Find-Uv


# =========================================================================== #
# the conversion keeps torch.load weights-only
# =========================================================================== #
class TestConverterEnvironment:
    """Checking torch's version is not enough: with
    ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`` (exported by many torch users)
    ``torch.load`` would unpickle arbitrary objects."""

    STANDIN = (b"import os\nload_original_state_dict = None\n"
               b"class Sam3VideoModel:\n    load_state_dict = save_pretrained = None\n"
               b"if __name__ == \"__main__\":\n"
               b"    print('POLICY no=%r force=%r' % ("
               b"os.environ.get('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'), "
               b"os.environ.get('TORCH_FORCE_WEIGHTS_ONLY_LOAD')))\n")

    def test_conversion_forces_weights_only_loading(self, sam3_home, tmp_path, monkeypatch):
        monkeypatch.setattr(bs, "CONVERT_SCRIPT_SHA256", hashlib.sha256(self.STANDIN).hexdigest())
        monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        monkeypatch.delenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", raising=False)
        checkpoint = tmp_path / "in" / "sam3.pt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"")

        class ProbeThenReal(bs.CommandRunner):
            def run(self, argv, **kw):
                if list(argv)[1:2] == ["-c"]:
                    report = {"python_version": "3.11.9", "torch": "2.13.0",
                              "torchvision": "0.28.0", "transformers": "5.16.1",
                              "sam3gimpd": "0.1.1"}
                    return bs.CommandResult(list(argv), 0, ["SAM3PROBE" + json.dumps(report)])
                return super().run(argv, **kw)

        lines = []
        bs.convert_original_checkpoint(
            str(checkpoint), out_dir=str(tmp_path / "out"), python=sys.executable,
            runner=ProbeThenReal(), opener=lambda _url: self.STANDIN, on_line=lines.append)
        policy = [ln for ln in lines if ln.startswith("POLICY")]
        assert policy == ["POLICY no=None force='1'"], lines

    def test_the_runner_can_remove_a_variable(self, sam3_home, monkeypatch):
        monkeypatch.setenv("SAM3_TEST_DROP_ME", "x")
        report = _child_report(
            "import os, json; print(json.dumps({'v': os.environ.get('SAM3_TEST_DROP_ME')}))",
            env={"SAM3_TEST_DROP_ME": None})
        assert report["v"] is None


# =========================================================================== #
# token validation never sends the token to a redirect target
# =========================================================================== #
class TestTokenRedirects:
    @staticmethod
    def _servers():
        seen = []

        class Collect(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(("other", self.headers.get("Authorization")))
                body = b'{"name": "x"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        other = http.server.HTTPServer(("127.0.0.1", 0), Collect)

        class Redirect(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(("first", self.headers.get("Authorization")))
                self.send_response(302)
                self.send_header("Location", "http://localhost:%d/collect" % other.server_port)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass

        first = http.server.HTTPServer(("127.0.0.1", 0), Redirect)
        for srv in (first, other):
            threading.Thread(target=srv.serve_forever, daemon=True).start()
        return first, other, seen

    def test_the_token_does_not_follow_a_redirect(self):
        first, other, seen = self._servers()
        try:
            status, _body = bs._http_json(
                "http://127.0.0.1:%d/api/whoami-v2" % first.server_port, token="hf_" + "B" * 30)
        finally:
            for srv in (first, other):
                srv.shutdown()
                srv.server_close()
        leaked = [auth for host, auth in seen if host == "other" and auth]
        assert leaked == [], "the token was sent to the redirect target"
        assert status == 302

    def test_plain_http_is_not_a_huggingface_host(self):
        assert not bs._is_hf_host("http://huggingface.co/api/whoami-v2")
        assert bs._is_hf_host("https://huggingface.co/api/whoami-v2")
        assert bs._is_hf_host("https://cdn-lfs.hf.co/x")

    def test_the_gate_check_sends_no_token_over_http(self):
        sent = []

        def opener(url, headers=None, timeout=None, method=None):
            sent.append(dict(headers or {}))
            err = urllib.error.HTTPError(url, 401, "no", {}, None)
            raise err

        bs._http_head("http://huggingface.co/facebook/sam3/resolve/main/config.json",
                      token="hf_" + "C" * 30, opener=opener)
        assert sent and "Authorization" not in sent[0]


# =========================================================================== #
# output after the probe's JSON is ignored
# =========================================================================== #
class TestProbeTrailingOutput:
    """stderr is merged into the probe's output, so anything printed at exit
    must not join the JSON's line ("Extra data")."""

    REPORT = {"python_version": "3.11.9", "executable": "/env/python", "torch": "2.13.0",
              "cuda": True, "transformers": "5.16.1", "sam3gimpd": "0.1.1"}

    def test_trailing_text_on_the_same_line(self, tmp_path):
        python = tmp_path / "python"
        python.write_text("")
        runner = Recorder(lines=["SAM3PROBE" + json.dumps(self.REPORT)
                                 + "Exception ignored in: <function _at_exit>",
                                 "Traceback (most recent call last):"])
        probe = bs.probe_interpreter(str(python), runner=runner)
        assert probe["ok"], probe["error"]
        assert probe["torch"] == "2.13.0"

    @POSIX_ONLY
    def test_a_real_interpreter_that_prints_at_exit(self, sam3_home, tmp_path):
        wrapper = tmp_path / "python3"
        wrapper.write_text("#!/bin/sh\n\"%s\" \"$@\"\nrc=$?\n"
                           "printf 'Warning: leaked semaphore at shutdown\\n' >&2\n"
                           "exit $rc\n" % sys.executable)
        wrapper.chmod(0o755)
        probe = bs.probe_interpreter(str(wrapper))
        assert probe["ok"], probe["error"]
        assert probe["python_version"].startswith("%d.%d" % sys.version_info[:2])


# =========================================================================== #
# two error paths
# =========================================================================== #
class TestErrorPaths:
    def test_a_network_error_names_the_uv_step(self, sam3_home):
        class Down(bs.Downloader):
            def download(self, url, dest, **kw):
                raise urllib.error.URLError(OSError(-2, "Name or service not known"))

        outcome = bs.Installer(_plan(), runner=Recorder(), downloader=Down()).run()
        assert not outcome.ok
        assert outcome.failed_step == "uv"
        assert "Name or service not known" in (outcome.error or "")

    @pytest.mark.parametrize("machine", ["riscv64", "ppc64le", "s390x", "loongarch64"])
    def test_the_plan_refuses_a_host_uv_does_not_build_for(self, sam3_home, machine):
        """The dialog's refresh() catches UnsupportedPlatform; a plain
        BootstrapError from uv_asset_name escaped it."""
        with pytest.raises(bs.UnsupportedPlatform):
            bs.build_install_plan(accelerator=bs.Accelerator("cpu", "t"),
                                  platform_name="Linux", machine=machine, env={})

    @pytest.mark.parametrize("machine", ["riscv64", "ppc64le", "s390x", "loongarch64"])
    def test_the_blocker_names_it(self, machine):
        assert bs.platform_blocker("Linux", machine)

    def test_every_supported_pair_has_a_uv(self):
        for (kind, mach) in bs._UV_TRIPLES:
            if bs.platform_blocker(kind, mach) is None:
                assert bs.uv_asset_name(kind, mach) in bs.UV_SHA256


# =========================================================================== #
# diagnose.py is pasted into GIMP's Python console
# =========================================================================== #
class TestDiagnosePaste:
    """The console runs a paste line by line: a blank line inside a block ends
    it, and without one after it the next statement is a syntax error."""

    MODULES = ("sam3_gimp", "client", "bootstrap", "gimpbridge", "outputs", "contours")

    @staticmethod
    def _paste(monkeypatch, capfd, directory, plug_in_path):
        gimp = types.SimpleNamespace(directory=lambda: str(directory),
                                     gimprc_query=lambda _name: plug_in_path)
        monkeypatch.setitem(sys.modules, "gi", types.ModuleType("gi"))
        repository = types.ModuleType("gi.repository")
        repository.Gimp = gimp
        monkeypatch.setitem(sys.modules, "gi.repository", repository)
        monkeypatch.setattr(sys, "path", list(sys.path))
        for name in TestDiagnosePaste.MODULES + ("launcher", "ui", "ui.canvas",
                                                 "ui.main_dialog", "ui.setup_dialog"):
            monkeypatch.setitem(sys.modules, name, None)  # restored afterwards...
            monkeypatch.delitem(sys.modules, name)        # ...and imported afresh here
        console = code.InteractiveConsole({"__name__": "__main__"})
        for line in (TOOLS / "diagnose.py").read_text(encoding="utf-8").splitlines():
            console.push(line)
        assert console.push("") is False, "the last statement is not finished"
        out, err = capfd.readouterr()
        assert err == ""
        return out

    def _plug_in(self, folder):
        (folder / "ui").mkdir(parents=True)
        for name in self.MODULES + ("ui/__init__", "ui/canvas", "ui/main_dialog",
                                    "ui/setup_dialog"):
            (folder / (name + ".py")).write_text("")
        (folder / "launcher.py").write_text(
            "def _path():\n    return %r\n"
            "base_dir = server_log = crash_log = runtime_file = settings_file = _path\n"
            "configured_python = venv_python = _path\n"
            "def build_command(stub):\n    return ['the-daemon']\n"
            "def read_runtime_info():\n    return {}\n"
            "def find_or_spawn(timeout):\n    raise RuntimeError('no daemon here')\n"
            % str(folder))
        return folder

    @pytest.mark.parametrize("where", ["profile", "preferences"])
    def test_it_runs_and_finds_the_plug_in(self, tmp_path, monkeypatch, capfd, where):
        profile = tmp_path / "profile"
        root = profile / "plug-ins" if where == "profile" else tmp_path / "more"
        folder = self._plug_in(root / "sam3_gimp")
        monkeypatch.setattr(sys, "path", [p for p in sys.path
                                          if not os.path.isfile(os.path.join(p, "sam3_gimp.py"))])
        out = self._paste(monkeypatch, capfd, profile,
                          os.pathsep.join(["${gimp_dir}/plug-ins", str(tmp_path / "more")]))
        assert re.search(r"plug-in dir +%s\n" % re.escape(str(folder)), out)
        assert not re.search(r"^(ui\.)?\w+ +FAILED: ", out.replace("find_or_spawn", "-"), re.M), out
        assert "the-daemon" in out and "no daemon here" in out
        assert out.rstrip().endswith("Copy everything above into the issue / chat.")

    def test_a_plug_in_it_cannot_find_is_not_called_the_problem(self, tmp_path, monkeypatch,
                                                               capfd):
        monkeypatch.setattr(sys, "path", [p for p in sys.path
                                          if not os.path.isfile(os.path.join(p, "sam3_gimp.py"))])
        out = self._paste(monkeypatch, capfd, tmp_path / "profile", None)
        assert "NOT FOUND - set PLUGIN_DIR" in out and "this is the problem" not in out
        assert str(tmp_path / "profile" / "plug-ins" / "sam3_gimp") in out


# =========================================================================== #
# dev_sync --clean through a link to the checkout
# =========================================================================== #
def _git(repo: Path, *args) -> str:
    proc = subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
         "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main", "-C", str(repo)]
        + list(args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    return proc.stdout.decode("utf-8", "replace")


@pytest.fixture
def git_sandbox(tmp_path, monkeypatch):
    """git that reads none of the developer's configuration."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    empty = tmp_path / "gitconfig"
    empty.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    return tmp_path


def _plugin_repo(root: Path) -> Path:
    src = root / "plugin" / "sam3_gimp"
    (src / "_daemon").mkdir(parents=True)
    (src / "sam3_gimp.py").write_bytes(b"#!/usr/bin/env python3\n__version__ = '9.9.9'\n")
    (src / "client.py").write_bytes(b"CLIENT = 1\n\nprint('two lines')\n")
    (src / "LICENSE").write_bytes(b"MIT\nlicence text\n")
    (src / "_daemon" / "pyproject.toml").write_bytes(b'[project]\nname = "x"\n')
    _git(root, "init", "-q")
    _git(root, "config", "core.autocrlf", "false")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    return src


class TestDevSyncClean:
    """``--clean`` deleted untracked files in the checkout when the target
    resolved to the source -- a plug-ins entry that is a link to the
    checkout is the natural way to develop."""

    @POSIX_ONLY
    def test_a_target_linked_to_the_source_is_refused(self, git_sandbox):
        dev_sync = _load_tool("_under_test_dev_sync", TOOLS / "dev_sync.py")
        src = _plugin_repo(git_sandbox / "checkout")
        notes = src / "my-notes.txt"
        notes.write_text("untracked work")
        plug_ins = git_sandbox / "gimp" / "plug-ins"
        plug_ins.mkdir(parents=True)
        (plug_ins / "sam3_gimp").symlink_to(src, target_is_directory=True)
        with pytest.raises(ValueError):
            dev_sync.sync(src, plug_ins, clean=True)
        assert notes.exists(), "--clean deleted an untracked file in the checkout"

    def test_a_target_inside_the_source_is_refused(self, git_sandbox):
        dev_sync = _load_tool("_under_test_dev_sync", TOOLS / "dev_sync.py")
        src = _plugin_repo(git_sandbox / "checkout")
        with pytest.raises(ValueError):
            dev_sync.sync(src, src)

    def test_a_source_inside_the_target_is_refused(self, git_sandbox):
        dev_sync = _load_tool("_under_test_dev_sync", TOOLS / "dev_sync.py")
        src = _plugin_repo(git_sandbox / "plug-ins" / "sam3_gimp" / "nested")
        with pytest.raises(ValueError):
            dev_sync.sync(src, git_sandbox / "plug-ins", clean=True)
        assert (src / "client.py").exists()

    def test_the_cli_reports_it(self, git_sandbox, capsys):
        dev_sync = _load_tool("_under_test_dev_sync", TOOLS / "dev_sync.py")
        src = _plugin_repo(git_sandbox / "checkout")
        code = dev_sync.main(["--source", str(src), "--dest", str(src), "--clean"])
        assert code == 2
        assert "source" in capsys.readouterr().err

    def test_an_ordinary_target_still_syncs(self, git_sandbox):
        dev_sync = _load_tool("_under_test_dev_sync", TOOLS / "dev_sync.py")
        src = _plugin_repo(git_sandbox / "checkout")
        report = dev_sync.sync(src, git_sandbox / "gimp" / "plug-ins", clean=True)
        assert "sam3_gimp.py" in report.created


# =========================================================================== #
# the release zip is built from committed bytes
# =========================================================================== #
class TestReleaseFromCommittedBytes:
    """Git for Windows checks out with ``core.autocrlf=true``: the same commit
    gave a different zip there, with CRLF text and a ``\\r`` in the entry
    script's shebang."""

    def test_an_autocrlf_checkout_builds_the_same_zip(self, git_sandbox, tmp_path, monkeypatch):
        build_release = _load_tool("_under_test_build_release", TOOLS / "build_release.py")
        src = _plugin_repo(git_sandbox / "repo")
        monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
        lf_zip = build_release.build(tmp_path / "lf.zip", src)

        repo = git_sandbox / "repo"
        _git(repo, "config", "core.autocrlf", "true")
        for path in src.rglob("*"):
            if path.is_file():
                path.unlink()
        _git(repo, "checkout", "--", ".")
        assert b"\r\n" in (src / "sam3_gimp.py").read_bytes(), "the checkout is not CRLF"
        assert build_release.uncommitted_changes(src) == []

        crlf_zip = build_release.build(tmp_path / "crlf.zip", src)
        with zipfile.ZipFile(crlf_zip) as zf:
            entry = zf.read("sam3_gimp/sam3_gimp.py")
        assert entry.startswith(b"#!/usr/bin/env python3\n"), entry[:30]
        assert b"\r" not in entry
        assert Path(crlf_zip).read_bytes() == Path(lf_zip).read_bytes()

    def test_allow_dirty_still_ships_the_working_tree(self, git_sandbox, tmp_path):
        build_release = _load_tool("_under_test_build_release", TOOLS / "build_release.py")
        src = _plugin_repo(git_sandbox / "repo")
        (src / "client.py").write_bytes(b"CLIENT = 2\n")
        out = build_release.build(tmp_path / "dirty.zip", src, allow_dirty=True)
        with zipfile.ZipFile(out) as zf:
            assert zf.read("sam3_gimp/client.py") == b"CLIENT = 2\n"

    def test_gitattributes_keeps_text_lf(self):
        attributes = REPO_ROOT / ".gitattributes"
        assert attributes.is_file()
        lines = [ln.split() for ln in attributes.read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.lstrip().startswith("#")]
        assert ["*", "text=auto", "eol=lf"] in lines
        assert ["*.jpg", "binary"] in lines
