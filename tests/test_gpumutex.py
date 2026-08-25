"""Tests for kernelthing's wiring into gpumutex.

The mutual exclusion itself lives in ``libgpumutex.so`` and is the ``gpumutex``
package's own business. What is tested here is everything kernelthing does
around it: the environment handed to agent and benchmark processes, the lock
directory reaching through the sandbox's tmpfs, and the one property the whole
off-lock build path rests on -- that compiling a CUDA extension with
``TORCH_CUDA_ARCH_LIST`` set claims no card.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import gpumutex
import pytest

from kernelthing import gpupool, opencode_client, sandbox


def test_apply_env_configures_gpumutex() -> None:
    env: dict[str, str] = {}
    gpupool.apply_gpumutex_env(env, [0, 1])
    assert gpumutex.LIBRARY_PATH in env["LD_PRELOAD"].split()
    assert env["GPUMUTEX_VISIBLE_DEVICES"] == "0,1"
    # One card per process tree: agents and the bench must never share one.
    assert env["GPUMUTEX_NUM_DEVICES"] == "1"
    assert env["GPUMUTEX_LOCK_DIR"] == str(gpupool.lock_dir())
    # Fail-closed: a process that somehow loses the preload sees no GPU.
    assert env["CUDA_VISIBLE_DEVICES"] == ""


def test_apply_env_is_idempotent() -> None:
    # Nested application (orchestrator env -> bench env) must not stack preloads.
    env: dict[str, str] = {}
    gpupool.apply_gpumutex_env(env, [0])
    gpupool.apply_gpumutex_env(env, [0])
    assert env["LD_PRELOAD"].split().count(gpumutex.LIBRARY_PATH) == 1


def test_outer_pool_wins_when_not_overwriting() -> None:
    # `kernelthing score` run from inside an agent: the agent's pool stands, so
    # the scorer probes (and adopts) the cards its own tree already holds.
    env = {"GPUMUTEX_VISIBLE_DEVICES": "3"}
    gpupool.apply_gpumutex_env(env, [0, 1], overwrite_pool=False)
    assert env["GPUMUTEX_VISIBLE_DEVICES"] == "3"
    gpupool.apply_gpumutex_env(env, [0, 1])
    assert env["GPUMUTEX_VISIBLE_DEVICES"] == "0,1"


def test_apply_reports_exactly_what_it_changed() -> None:
    # bench._gpu_env restores from this report around a scoring run, so it has to
    # round-trip: anything written but not reported would leak into the next one.
    env = {"CUDA_VISIBLE_DEVICES": "3", "UNRELATED": "keep"}
    before = dict(env)
    previous = gpupool.apply_gpumutex_env(env, [0])

    assert set(previous) == {k for k in env if env[k] != before.get(k)}
    assert "UNRELATED" not in previous, "untouched variables must not be reported"
    assert previous["CUDA_VISIBLE_DEVICES"] == "3", "must report the value it replaced"

    for key, value in previous.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    assert env == before


def test_build_env_injects_gpumutex() -> None:
    env, _ = opencode_client.build_opencode_env(gpu_pool=[0])
    assert gpumutex.LIBRARY_PATH in env["LD_PRELOAD"].split()
    assert env["GPUMUTEX_VISIBLE_DEVICES"] == "0"
    assert env["CUDA_VISIBLE_DEVICES"] == ""


def test_sandbox_binds_lock_dir_through_tmpfs(tmp_path: Path) -> None:
    # bwrap masks /tmp with a fresh tmpfs, so without an explicit bind the
    # sandboxed process would queue on lockfiles nobody else can see.
    argv = sandbox.wrap(
        ["true"], project_dir=tmp_path, writable=True, ncu=False, gpu_indices=[0]
    )
    locks = str(gpupool.lock_dir())
    assert ["--bind", locks, locks] == argv[argv.index(locks) - 1: argv.index(locks) + 2]
    assert argv.index("/tmp") < argv.index(locks), "the bind must come after --tmpfs /tmp"


def test_missing_library_is_refused_not_silently_unprotected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A bad LD_PRELOAD path is skipped by the loader with a warning, so every
    # process would run unlocked. There is no safe fallback: refuse instead.
    monkeypatch.setattr(gpumutex, "LIBRARY_PATH", "/nonexistent/libgpumutex.so")
    with pytest.raises(FileNotFoundError, match=re.escape("libgpumutex.so")):
        gpupool.apply_gpumutex_env({}, [0])


def _gpu_box() -> bool:
    """True if there is a real card here to claim (and torch to claim it with)."""
    return importlib.util.find_spec("torch") is not None and Path("/dev/nvidia0").exists()


def _cuda_build_toolchain() -> bool:
    """True if we can actually compile a CUDA extension (torch + nvcc present)."""
    if importlib.util.find_spec("torch") is None:
        return False
    if shutil.which("nvcc"):
        return True
    cuda_home = os.environ.get("CUDA_HOME") or "/usr/local/cuda"
    return (Path(cuda_home) / "bin" / "nvcc").exists()


# Runs in a fresh interpreter under gpumutex: compile a trivial CUDA extension,
# then report whether a CUDA context was created and what CVD was left behind.
_ARCH_BUILD_DRIVER = r"""
import json, os, tempfile, torch
from torch.utils.cpp_extension import load_inline
mod = load_inline(
    name="kt_archtest",
    cpp_sources="int answer();",
    cuda_sources="#include <torch/extension.h>\n__global__ void noop(){}\nint answer(){return 42;}\n",
    functions=["answer"],
    verbose=False,
    build_directory=tempfile.mkdtemp(),
)
print(json.dumps({
    "answer": mod.answer(),
    "cuda_initialized": bool(torch.cuda.is_initialized()),
    "cvd": os.environ.get("CUDA_VISIBLE_DEVICES"),
}))
"""


# Runs in a fresh interpreter under gpumutex and actually puts work on the GPU.
_GPU_WORK_DRIVER = r"""
import json, os, torch
x = torch.randn(8).cuda()
print(json.dumps({"sum": float(x.sum()) == float(x.sum()),
                  "cvd": os.environ.get("CUDA_VISIBLE_DEVICES")}))
"""


def _run_under_gpumutex(driver: str, lock_dir: Path, **extra: str) -> tuple[
    subprocess.CompletedProcess[str], Path
]:
    """Run *driver* in a fresh interpreter with kernelthing's own gpumutex env,
    pointed at a private lock directory so a claim can't disturb a real run."""
    env = dict(os.environ, **extra)
    gpupool.apply_gpumutex_env(env, [0])
    env["GPUMUTEX_LOCK_DIR"] = str(lock_dir)
    proc = subprocess.run(
        [sys.executable, "-c", driver],
        capture_output=True, text=True, env=env, timeout=600,
    )
    return proc, lock_dir


@pytest.mark.skipif(not _gpu_box(), reason="needs torch + a real GPU 0 to claim")
@pytest.mark.xfail(
    strict=True,
    reason="libgpumutex hooks cuInit, but CUDA 13's libcudart reaches the driver "
           "through cuGetProcAddress_v2, so torch never calls the wrapper and "
           "nothing is ever claimed. Drop this marker once gpumutex hooks it.",
)
def test_running_gpu_work_claims_a_card(tmp_path: Path) -> None:
    """The positive control for every "nothing was claimed" assertion below.

    torch does not call into the driver until work actually reaches the GPU, so a
    test that only ever checks *no card was claimed* passes just as happily when
    the interposition is broken end to end. This one runs real GPU work and
    asserts the claim did happen -- without it, the build test below proves
    nothing.
    """
    proc, locks = _run_under_gpumutex(_GPU_WORK_DRIVER, tmp_path / "locks")
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    # gpumutex rewrites CUDA_VISIBLE_DEVICES (C env and os.environ) with the card
    # it took, replacing the blank apply_gpumutex_env leaves as the backstop.
    assert out["cvd"] == "0", f"GPU work should have claimed card 0; CVD={out['cvd']!r}"
    assert locks.is_dir() and sorted(p.name for p in locks.iterdir()), "no lockfiles taken"


@pytest.mark.skipif(not _cuda_build_toolchain(), reason="needs torch + nvcc to compile")
@pytest.mark.skipif(not _gpu_box(), reason="needs a real GPU 0 to claim")
def test_arch_list_build_creates_no_context_and_claims_no_card(tmp_path: Path) -> None:
    """Compiling a CUDA extension with ``TORCH_CUDA_ARCH_LIST`` set must not create
    a CUDA context -- so under gpumutex the build claims no card. That is exactly
    what lets builds run outside the GPU lock and overlap across agents.

    ``cuda_initialized`` is the load-bearing assertion: it asks torch directly and
    holds no matter what gpumutex does. The CVD check is only worth anything
    paired with ``test_running_gpu_work_claims_a_card`` -- on its own, "no card
    was claimed" is what a completely broken interposition looks like too.
    """
    proc, locks = _run_under_gpumutex(
        _ARCH_BUILD_DRIVER, tmp_path / "locks", TORCH_CUDA_ARCH_LIST="8.9"
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["answer"] == 42
    assert out["cuda_initialized"] is False, "arch-list build must not initialize CUDA"
    assert out["cvd"] == "", f"gpumutex should not have claimed a card; CVD={out['cvd']!r}"
    assert not (locks.is_dir() and any(locks.iterdir())), "build should take no lockfile"
