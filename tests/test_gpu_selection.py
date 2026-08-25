"""Tests for how a run picks its GPU pool.

The pool is what everything downstream is keyed on -- which cards gpumutex may
claim, which device nodes the sandbox binds, which architectures builds compile
for -- so picking it wrong is silent and expensive: a multi-GPU box idling on
card 0, or a problem timed against a baseline measured on a different model.
Nothing here needs a real GPU; the machine is faked so the precedence rules
themselves are what is under test.
"""

from __future__ import annotations

import pytest

from kernelthing import cli, gpupool, sandbox

# A deliberately mixed box: same vendor, two architectures, neither one card 0.
FAKE_GPUS = [
    {"index": 0, "name": "NVIDIA GeForce RTX 5090", "arch": "sm_120"},
    {"index": 1, "name": "NVIDIA GeForce RTX 4070", "arch": "sm_89"},
    {"index": 2, "name": "NVIDIA GeForce RTX 5090", "arch": "sm_120"},
]


@pytest.fixture
def fake_box(monkeypatch: pytest.MonkeyPatch) -> None:
    by_index = {int(g["index"]): g for g in FAKE_GPUS}
    monkeypatch.setattr(gpupool, "discover_gpus", lambda: list(FAKE_GPUS))
    monkeypatch.setattr(gpupool, "gpu_name", lambda i: str(by_index[i]["name"]))
    monkeypatch.setattr(gpupool, "gpu_architecture", lambda i: str(by_index[i]["arch"]))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


class _Problem:
    """Stand-in for the one Problem field selection reads."""

    def __init__(self, gpu: str, name: str = "fake_problem") -> None:
        self.gpu = gpu
        self.name = name


def test_problem_model_selects_every_matching_card(fake_box: None) -> None:
    # Not [0]: the pool is every card of the problem's model, so a run can spread
    # agents across both 5090s.
    assert cli.select_gpus(None, _Problem("NVIDIA GeForce RTX 5090")) == [0, 2]


def test_problem_model_selects_a_card_that_is_not_zero(fake_box: None) -> None:
    # The regression that matters: defaulting to card 0 would score this problem
    # on the wrong architecture entirely.
    assert cli.select_gpus(None, _Problem("NVIDIA GeForce RTX 4070")) == [1]


def test_without_a_problem_the_pool_is_homogeneous(fake_box: None) -> None:
    # Bootstrap has no problem yet, so it matches the default device's model and
    # arch -- never a mix, whose timings would not be comparable.
    assert cli.select_gpus(None) == [0, 2]


def test_explicit_gpu_flag_wins(fake_box: None) -> None:
    assert cli.select_gpus([1], _Problem("NVIDIA GeForce RTX 5090")) == [1]


def test_cuda_visible_devices_is_an_explicit_choice(
    fake_box: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,2")
    assert cli.select_gpus(None, _Problem("NVIDIA GeForce RTX 5090")) == [1, 2]


def test_blank_cuda_visible_devices_is_not_a_choice(
    fake_box: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # kernelthing blanks CVD on every subprocess it spawns (the fail-closed
    # backstop), so a nested run inherits "" -- which must not read as "card 0".
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert cli.select_gpus(None, _Problem("NVIDIA GeForce RTX 4070")) == [1]


def test_unmatched_model_is_left_for_the_guard_to_refuse(fake_box: None) -> None:
    # No card fits, so selection hands back what is visible and _check_gpu_model
    # rejects the run by name rather than quietly scoring on the wrong card.
    pool = cli.select_gpus(None, _Problem("NVIDIA H100"))
    assert pool == [0, 1, 2]
    err = cli._check_gpu_model(_Problem("NVIDIA H100"), pool)  # type: ignore[arg-type]
    assert err and "NVIDIA H100" in err


def test_sandbox_falls_back_to_the_cards_that_exist(fake_box: None) -> None:
    nodes = sandbox._nvidia_nodes([])
    assert [n for n in nodes if n.startswith("/dev/nvidia") and n[11:].isdigit()] == [
        "/dev/nvidia0", "/dev/nvidia1", "/dev/nvidia2",
    ]


# --- crossing the sandbox boundary -------------------------------------------
# bwrap binds only the pool's /dev/nvidia<i> nodes, and NVML enumerates what it
# can see, so inside a sandbox holding just /dev/nvidia1 nvidia-smi calls that
# card index 0. Re-detecting there would point gpumutex at $LOCK_DIR/0 -- another
# card's lockfile on the host -- and exclusion would silently stop working.
SANDBOX_VIEW = [{"index": 0, "name": "NVIDIA GeForce RTX 4070", "arch": "sm_89"}]


@pytest.fixture
def sandbox_box(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sandbox that can see only host card 1, renumbered to 0."""
    monkeypatch.setattr(gpupool, "discover_gpus", lambda: list(SANDBOX_VIEW))
    monkeypatch.setattr(gpupool, "gpu_name", lambda i: "NVIDIA GeForce RTX 4070" if i == 0 else f"GPU {i}")
    monkeypatch.setattr(gpupool, "gpu_architecture", lambda i: "sm_89" if i == 0 else "unknown")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("GPUMUTEX_VISIBLE_DEVICES", "1")


def test_inherited_pool_survives_the_sandbox_renumbering(sandbox_box: None) -> None:
    # Host index 1, not the 0 that nvidia-smi reports in here.
    assert cli.select_gpus(None, _Problem("NVIDIA GeForce RTX 4070")) == [1]


def test_inherited_pool_loses_to_an_explicit_flag(sandbox_box: None) -> None:
    assert cli.select_gpus([2]) == [2]


def test_model_check_defers_on_an_inherited_pool(sandbox_box: None) -> None:
    # Host card 1 does not resolve to itself in here, so the check cannot be made
    # -- and refusing the run because we cannot look would break every sandboxed
    # score. The host already checked before spawning the sandbox.
    assert cli._check_gpu_model(_Problem("NVIDIA GeForce RTX 4070"), [1]) is None  # type: ignore[arg-type]


def test_model_check_never_reads_a_renumbered_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The trap a "skip what nvidia-smi cannot see" rule falls into.

    With host cards 1 and 2 bound into one sandbox they renumber to 0 and 1, so
    host index 1 *is* visible here -- as host card 2. Looking it up would compare
    the problem against the wrong card's model and reject a perfectly good run.
    """
    monkeypatch.setattr(gpupool, "discover_gpus", lambda: [
        {"index": 0, "name": "NVIDIA GeForce RTX 4070", "arch": "sm_89"},
        {"index": 1, "name": "NVIDIA GeForce RTX 5090", "arch": "sm_120"},
    ])
    monkeypatch.setattr(gpupool, "gpu_name", lambda i: "NVIDIA GeForce RTX 5090" if i == 1 else "NVIDIA GeForce RTX 4070")
    monkeypatch.setenv("GPUMUTEX_VISIBLE_DEVICES", "1,2")
    assert cli._check_gpu_model(_Problem("NVIDIA GeForce RTX 4070"), [1, 2]) is None  # type: ignore[arg-type]


def test_model_check_still_catches_a_visible_mismatch(fake_box: None) -> None:
    err = cli._check_gpu_model(_Problem("NVIDIA GeForce RTX 4070"), [0, 1])  # type: ignore[arg-type]
    assert err is not None
    assert "GPU 0" in err and "GPU 1" not in err, err


def test_inherited_pool_ignores_a_blank_or_junk_value(
    fake_box: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPUMUTEX_VISIBLE_DEVICES", "")
    assert gpupool.inherited_pool() == []
    assert cli.select_gpus(None, _Problem("NVIDIA GeForce RTX 4070")) == [1]
