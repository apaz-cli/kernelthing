"""The GPU pool: device discovery, the gpumutex lock directory, and its environment.

kernelthing gives each GPU-using process tree exclusive use of one card. The
mechanism that enforces this lives entirely in ``libgpumutex.so`` (the
``gpumutex`` package, LD_PRELOAD'd into everything the orchestrator spawns): on
the first real CUDA call, a preloaded process queues for a free card out of
``GPUMUTEX_VISIBLE_DEVICES``, flocks that card's lockfile under
``GPUMUTEX_LOCK_DIR``, and pins ``CUDA_VISIBLE_DEVICES`` to it for the rest of
the tree. Nothing in this module takes a GPU lock; it is everything the
orchestrator does *around* gpumutex, before any preloaded process exists:

* **Identify cards** (``gpu_uuid``, ``gpu_name``, ``gpu_architecture``,
  ``discover_gpus``, ``warm_cache``): cached ``nvidia-smi`` queries.

* **Locate the lock directory** (``lock_dir``): the one directory gpumutex keeps
  its per-card lockfiles and wait queue in, created here so bubblewrap can bind
  it into each sandbox at the same path (see ``sandbox.wrap``). Every process on
  the box under gpumutex therefore queues on the same files -- across sandboxes,
  across kernelthing instances, and alongside anything else the user runs under
  ``gpumutex-run``.

* **Build gpumutex's environment** (``apply_gpumutex_env``): name the pool in
  ``GPUMUTEX_VISIBLE_DEVICES``, ask for one card per tree, point at the lock
  directory, inject ``LD_PRELOAD``, blank ``CUDA_VISIBLE_DEVICES``
  (fail-closed), and set ``TORCH_CUDA_ARCH_LIST`` so kernel builds never touch
  CUDA and can run outside the lock.

* **Choose the pool and warn about it** (``candidate_gpus``,
  ``check_architecture_mismatch``).

gpumutex names cards by index, resolved against ``/dev/nvidiaN`` -- a physical
device node, not a CUDA enumeration slot -- so the pool survives any masking or
reordering of ``CUDA_VISIBLE_DEVICES``. It does **not** survive being re-derived
from ``nvidia-smi`` inside a sandbox, which renumbers from what it can see; every
index here is a host index, and ``inherited_pool`` is how one crosses that
boundary intact. The physical UUID (``nvidia-smi --query-gpu=uuid``) is still what
``check_busy_gpus`` matches other people's compute processes on, since that is how
``nvidia-smi`` reports them.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
from collections.abc import MutableMapping
from pathlib import Path

import gpumutex

_GPUS_CACHE: list[dict[str, object]] | None = None
_UUID_CACHE: dict[int, str] = {}
_ARCH_CACHE: dict[int, str] = {}
_NAME_CACHE: dict[int, str] = {}

# Where libgpumutex keeps its per-card lockfiles and wait queue. Mirrors
# GPUMUTEX_LOCK_DIR_DEFAULT in the library: sharing the default is what makes
# kernelthing queue behind (and ahead of) anything else on the box running under
# plain ``gpumutex-run``. Overridable through the environment, like the library.
LOCK_DIR_DEFAULT = "/tmp/libgpumutex"


def _smi_query(index: int, field: str) -> str | None:
    """First non-empty line of ``nvidia-smi --id=<index> --query-gpu=<field>``.

    Returns ``None`` on any failure (no nvidia-smi, query error, empty output).
    """
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    with contextlib.suppress(Exception):
        out = subprocess.run(
            [smi, f"--id={index}", f"--query-gpu={field}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0:
            lines = out.stdout.strip().splitlines()
            if lines and lines[0].strip():
                return lines[0].strip()
    return None


def _parse_arch(cc: str) -> str:
    """Turn a ``compute_cap`` string (e.g. ``"9.0"``) into an SM arch (``"sm_90"``)."""
    major, minor = cc.split(".") if "." in cc else (cc, "0")
    return f"sm_{major}{minor}"


def gpu_uuid(index: int) -> str:
    """Physical UUID of CUDA device *index*, or a stable ``index-N`` fallback.

    Resolved once per index via ``nvidia-smi`` and cached. Any failure (no
    nvidia-smi, query error) degrades to ``index-<n>``, which matches no real
    device -- only ``check_busy_gpus`` reads this, so the cost of a failure is a
    missing advisory warning, never a missing lock.
    """
    if index in _UUID_CACHE:
        return _UUID_CACHE[index]
    uuid = _smi_query(index, "uuid") or f"index-{index}"
    _UUID_CACHE[index] = uuid
    return uuid


def env_indices(name: str) -> list[int]:
    """Device indices from a comma-separated env var, ignoring anything unparseable.

    Both variables that name a pool this way -- ``CUDA_VISIBLE_DEVICES`` and
    ``GPUMUTEX_VISIBLE_DEVICES`` -- go through here, so "what counts as a device
    list" is decided once. An empty list means the variable named nothing usable,
    which callers read as "not chosen" rather than "chose card 0".
    """
    raw = os.environ.get(name, "").strip()
    return [int(part) for part in (p.strip() for p in raw.split(",")) if part.isdigit()]


def inherited_pool() -> list[int]:
    """The pool this process tree was launched under, from ``GPUMUTEX_VISIBLE_DEVICES``.

    This is the authoritative pool identity across a sandbox boundary, and the
    reason matters: bubblewrap binds only the pool's ``/dev/nvidia<i>`` nodes, and
    NVML enumerates *what it can see*, so inside a sandbox holding only
    ``/dev/nvidia1`` ``nvidia-smi`` calls that card index **0**. Device nodes keep
    their numbers (the bind is path-for-path) and so do gpumutex's lockfiles, so
    host indices remain correct inside the sandbox -- but re-deriving them from
    ``nvidia-smi`` there would yield ``0``, whose lockfile is a *different card's*
    on the host. Exclusion would quietly stop working.

    So a sandboxed ``kernelthing score`` must inherit the pool rather than detect
    it. Empty when unset (nothing was inherited).
    """
    return env_indices("GPUMUTEX_VISIBLE_DEVICES")


def lock_dir() -> Path:
    """The directory libgpumutex coordinates through, created if absent.

    One shared directory holds a lockfile per card plus the wait queue, so every
    process on the box under gpumutex -- agents, benchmarks, separate kernelthing
    runs, anything launched with ``gpumutex-run`` -- lines up on the same files.
    Creating it here rather than leaving it to the library is what lets bwrap
    bind it into a sandbox (the bind source must exist first), and the sticky
    world-writable mode is what lets a second user share it.
    """
    d = Path(os.environ.get("GPUMUTEX_LOCK_DIR") or LOCK_DIR_DEFAULT)
    with contextlib.suppress(OSError):
        d.mkdir(parents=True, exist_ok=True)
        d.chmod(0o1777)
    return d


def gpu_architecture(index: int) -> str:
    """SM compute capability string for CUDA device *index* (e.g. ``"sm_90"``, ``"sm_120"``).

    Queried once per index via ``nvidia-smi`` and cached. Any failure degrades to
    ``"unknown"``; the caller can still proceed (the user has been warned).
    """
    if index in _ARCH_CACHE:
        return _ARCH_CACHE[index]
    cc = _smi_query(index, "compute_cap")
    arch = _parse_arch(cc) if cc else "unknown"
    _ARCH_CACHE[index] = arch
    return arch


def gpu_name(index: int) -> str:
    """Human-readable GPU product name for CUDA device *index*. Best-effort."""
    if index in _NAME_CACHE:
        return _NAME_CACHE[index]
    name = _smi_query(index, "name") or f"GPU {index}"
    _NAME_CACHE[index] = name
    return name


def check_architecture_mismatch(indices: list[int]) -> str | None:
    """If the given GPU indices have mixed SM architectures, return a warning
    message suitable for display. Returns ``None`` when homogeneous or information
    is unavailable.

    Mixed architectures mean the same compiled kernel (PTX/SASS) may not be valid
    on all devices and absolute timing comparisons across GPUs are meaningless.
    """
    if len(indices) <= 1:
        return None
    arches: dict[str, list[int]] = {}
    for i in indices:
        a = gpu_architecture(i)
        arches.setdefault(a, []).append(i)
    if len(arches) <= 1:
        return None
    lines = [
        "",
        "=" * 72,
        "WARNING: GPU architecture mismatch detected!",
        "Different GPUs may not run the same compiled kernel correctly, and",
        "absolute performance comparisons across architectures are not valid.",
        "",
    ]
    for arch, idxs in sorted(arches.items()):
        names = [f"  GPU {j} ({gpu_name(j)}, {arch})" for j in idxs]
        lines.extend(names)
    lines.append("")
    lines.append("Proceed only if you understand these implications.")
    lines.append("=" * 72)
    return "\n".join(lines)


def discover_gpus() -> list[dict[str, object]]:
    """Return every visible GPU as ``[{index, name, arch}, ...]``.

    Resolved once per process and cached -- the set of cards on a box does not
    change mid-run, and several callers (selection, the model check, the
    sandbox's device binding) each want the same answer. ``warm_cache`` fills
    this cache from its own query, so calling it first makes this free.

    If ``nvidia-smi`` is unavailable or errors, returns an empty list.
    """
    global _GPUS_CACHE
    if _GPUS_CACHE is not None:
        return _GPUS_CACHE
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    with contextlib.suppress(Exception):
        out = subprocess.run(
            [smi, "--query-gpu=index,name,compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0:
            result: list[dict[str, object]] = []
            for line in out.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",", 2)]
                if len(parts) < 2:
                    continue
                idx = int(parts[0].strip())
                name = parts[1].strip() if len(parts) > 1 else f"GPU {idx}"
                cc = parts[2].strip() if len(parts) > 2 else "0.0"
                result.append({"index": idx, "name": name, "arch": _parse_arch(cc)})
            _GPUS_CACHE = result
            return result
    return []


def visible_indices() -> list[int]:
    """Indices of every GPU visible from this process, in ``nvidia-smi`` order."""
    return [int(g["index"]) for g in discover_gpus()]  # type: ignore[call-overload]


def warm_cache() -> bool:
    """Populate every GPU cache -- name, architecture, UUID, and the visible-card
    list ``discover_gpus`` returns -- from one ``nvidia-smi`` call. Returns
    ``True`` when the query succeeded; ``False`` means fallback values are in play.

    Call this once at startup, before any per-GPU lookup, and the whole run pays
    the ``nvidia-smi`` startup penalty once instead of once per question asked.
    """
    global _GPUS_CACHE
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    fields = "index,name,compute_cap,uuid"
    with contextlib.suppress(Exception):
        out = subprocess.run(
            [smi, f"--query-gpu={fields}", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0:
            gpus: list[dict[str, object]] = []
            for line in out.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",", 3)]
                if len(parts) < 2:
                    continue
                idx = int(parts[0].strip())
                if len(parts) > 1 and parts[1]:
                    _NAME_CACHE[idx] = parts[1]
                if len(parts) > 2 and parts[2]:
                    _ARCH_CACHE[idx] = _parse_arch(parts[2])
                if len(parts) > 3 and parts[3]:
                    _UUID_CACHE[idx] = parts[3]
                gpus.append({
                    "index": idx,
                    "name": _NAME_CACHE.get(idx, f"GPU {idx}"),
                    "arch": _ARCH_CACHE.get(idx, "unknown"),
                })
            _GPUS_CACHE = gpus
            return True
    return False


def torch_arch_list(indices: list[int]) -> str:
    """``TORCH_CUDA_ARCH_LIST`` value covering the given GPUs (e.g. ``"8.9"`` for an
    RTX 4070, ``"8.9;12.0"`` for a mixed pool). Empty if no arch is determinable.

    Setting this lets ``torch.utils.cpp_extension`` pick its ``-gencode`` flags
    without calling ``torch.cuda.get_device_capability()`` -- so compilation never
    creates a CUDA context, never trips gpumutex into taking a card, and
    therefore runs *outside* the lock (concurrently across agents). The lock is
    then held only for the actual benchmark run, not the build.
    """
    seen: list[str] = []
    for i in indices:
        arch = gpu_architecture(i)  # e.g. "sm_89", "sm_120"
        digits = arch[3:] if arch.startswith("sm_") else ""
        if not digits.isdigit() or len(digits) < 2:
            continue
        cc = f"{digits[:-1]}.{digits[-1]}"  # sm_89 -> 8.9 ; sm_120 -> 12.0
        if cc not in seen:
            seen.append(cc)
    return ";".join(seen)


def apply_gpumutex_env(env: MutableMapping[str, str], indices: list[int], *,
                       overwrite_pool: bool = True) -> dict[str, str | None]:
    """Route CUDA in *env* through gpumutex for the given pool.

    Mutates *env* (an ``os.environ``-like mapping) in place, so that anything
    exec'd from it claims exactly one card out of *indices* on its first real
    CUDA call: adds ``libgpumutex.so`` to ``LD_PRELOAD`` (deduped by the library
    itself), names the pool in ``GPUMUTEX_VISIBLE_DEVICES``, asks for one card
    per process tree, and points ``GPUMUTEX_LOCK_DIR`` at the directory
    ``sandbox.wrap`` binds through, so a sandboxed agent queues with everyone
    else. ``TORCH_CUDA_ARCH_LIST`` is filled in (if unset) so kernel compilation
    doesn't create a CUDA context and can run outside the GPU lock.

    ``CUDA_VISIBLE_DEVICES`` is blanked as a fail-closed backstop: a process that
    somehow loses the preload sees no GPU rather than an unlocked one. gpumutex
    overwrites it with the card it actually claimed, in the C environment and in
    ``os.environ``, before the driver ever reads it.

    When *overwrite_pool* is ``False`` an already-set pool is left alone -- an
    outer pool wins, which is what makes ``kernelthing score`` run from inside an
    agent probe that agent's cards (and, having inherited the agent's claim, just
    adopt the card it already holds) rather than queue for a second one.

    Returns the previous value of every variable it changed (``None`` where the
    variable was unset). ``bench._gpu_env`` configures gpumutex by mutating the
    orchestrator's *own* ``os.environ`` -- which the pygpubench worker inherits --
    so it needs to put things back afterwards, and getting that list from the
    write itself is what stops a key from being left behind.
    """
    if not Path(gpumutex.LIBRARY_PATH).exists():
        # Without the library, LD_PRELOAD names a file the loader silently skips
        # and every process would run unlocked -- there is no safe fallback.
        raise FileNotFoundError(
            f"libgpumutex.so not found at {gpumutex.LIBRARY_PATH}; reinstall with `pip install gpumutex`"
        )
    use_pool = bool(indices) and (overwrite_pool or not env.get("GPUMUTEX_VISIBLE_DEVICES"))
    configured = gpumutex.preload_env(
        dict(env),
        visible_devices=list(indices) if use_pool else None,
        num_devices=1,
        lock_dir=lock_dir(),
    )
    configured["CUDA_VISIBLE_DEVICES"] = ""
    if not configured.get("TORCH_CUDA_ARCH_LIST"):
        arch = torch_arch_list(indices)
        if arch:
            configured["TORCH_CUDA_ARCH_LIST"] = arch

    # Apply exactly what differs. Diffing against the library's own return value
    # rather than copying a hand-listed set of names means a variable gpumutex
    # starts setting upstream reaches the child without an edit here -- and it
    # keeps a whole os.environ from being rewritten key by key.
    previous: dict[str, str | None] = {}
    for key, value in configured.items():
        if env.get(key) != value:
            previous[key] = env.get(key)
            env[key] = value
    return previous


def candidate_gpus(preferred: list[int] | None = None,
                   *, model: str | None = None,
                   arch: str | None = None) -> list[int]:
    """Return the pool of GPU indices to hand the shim: *preferred* if given, else
    every visible GPU matching *model*/*arch* (else all visible GPUs, else ``[0]``).

    No card is selected or locked here -- this only decides *which* cards are
    candidates. gpumutex owns all locking: given this pool it takes the first
    free card, and queues for one otherwise. Used by ``kernelthing score`` to
    build the pool it hands gpumutex.
    """
    if preferred:
        return list(preferred)
    gpus = discover_gpus()
    matched = [
        int(g["index"])  # type: ignore[call-overload]
        for g in gpus
        if (model is None or g["name"] == model) and (arch is None or g["arch"] == arch)
    ]
    if matched:
        return matched
    if gpus:
        return visible_indices()
    return [0]


def check_busy_gpus(indices: list[int], min_free_memory_gb: float = 1.0) -> str | None:
    """If any of the given GPUs is occupied by another workload, return a
    warning message suitable for display. Returns ``None`` when all are free
    or information is unavailable.

    A GPU counts as busy when it has a running compute process or less than
    ``min_free_memory_gb`` of free VRAM. Purely advisory — gpumutex's ``flock``
    is the real mutual exclusion; kernelthing queues on a busy card rather than
    misbehave. This just tells the user the pool isn't fully available. Note
    that a card busy with work *not* under gpumutex is not queued for at all:
    nothing outside the mutex is coordinated with, which is exactly when this
    warning earns its keep.
    """
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    busy: set[int] = set()

    # Compute processes on our cards, matched by UUID (cached via warm_cache).
    uuid_to_idx = {gpu_uuid(i): i for i in indices}
    with contextlib.suppress(Exception):
        r = subprocess.run(
            [smi, "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode == 0:
            for line in r.stdout.strip().splitlines():
                uuid = line.split(",")[0].strip()
                if uuid in uuid_to_idx:
                    busy.add(uuid_to_idx[uuid])

    # A card with almost no free VRAM is occupied even without a visible process.
    min_free_mb = min_free_memory_gb * 1024.0
    with contextlib.suppress(Exception):
        r = subprocess.run(
            [smi, "--query-gpu=index,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode == 0:
            for line in r.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3 or not parts[0].isdigit() or int(parts[0]) not in indices:
                    continue
                with contextlib.suppress(ValueError):
                    used_mb, total_mb = float(parts[1]), float(parts[2])
                    if total_mb > 0 and total_mb - used_mb < min_free_mb:
                        busy.add(int(parts[0]))

    if not busy:
        return None
    names = [f"GPU {i} ({gpu_name(i)})" for i in sorted(busy)]
    return (
        f"WARNING: {', '.join(names)} appear busy (running compute processes). "
        "gpumutex will queue on these cards — scoring will still work but will "
        "block until the other workload finishes."
    )

