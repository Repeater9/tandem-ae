"""Describe and publish one complete hardware cost profile."""
import ctypes
import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from orchestrator.profile_loader import load_profile_cost_model

PROFILE_README = """# Current cost profile

This is the single current dataset used by the offline searcher.

- `ce_transfer/costs.csv`: CE service costs by size and idle/busy state.
- `reduction/costs.csv`: reduction costs by datatype, SM allocation, source count, and size.
- `overlap/costs.csv`: measured CE/reduction overlap and inferred rates per GPU; `status` identifies rows where the model cannot infer positive rates. Rates use normalized progress per microsecond.
- `control/costs.csv`: measured components and assembled paths, selected by `record_type` and `backend` (`gdr` or `host`). All latency fields use microseconds.
- `manifest.json`: GPU and software versions, measurement settings, and table hashes.

Coordination path means are assembled from component means. Component rows retain
sample counts and percentiles; path rows contain means only.

Run `python3 -m profiler` to measure and publish all four tables. Each rank
uses one GPU. Control records the backend available on every rank.
Overlap rates use the transfer and reduction baselines from this run.
"""


def collect_platform_metadata(pci_ids: list[str], env: dict[str, str]) -> dict:
    """Identify the GPUs that participated in the coordination measurement."""
    if not pci_ids:
        raise ValueError("control measurement did not identify participating GPUs")
    models = []
    drivers = set()
    for pci_id in pci_ids:
        row = subprocess.check_output(
            ["nvidia-smi", "-i", pci_id, "--query-gpu=name,driver_version", "--format=csv,noheader"],
            env=env, text=True,
        )
        model, driver = row.strip().rsplit(", ", 1)
        models.append(model)
        drivers.add(driver)
    nvcc = subprocess.check_output(["nvcc", "--version"], env=env, text=True)
    return {"gpu_models": models, "cuda_toolkit": re.search(r"release ([\d.]+)", nvcc).group(1),
            "driver_versions": sorted(drivers)}


def publish(pending: Path, destination: Path) -> None:
    # Some network filesystems support directory rename but reject RENAME_EXCHANGE.
    # Serialize publishers and keep a recoverable sibling copy on those mounts.
    descriptor = os.open(destination.parent, os.O_RDONLY)
    previous = destination.with_name(f".{destination.name}.previous")
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        if previous.exists():
            if destination.exists():
                shutil.rmtree(previous)
            else:
                previous.rename(destination)
        if not destination.exists():
            pending.rename(destination)
            return
        libc = ctypes.CDLL(None, use_errno=True)
        if hasattr(libc, "renameat2"):
            if libc.renameat2(-100, os.fsencode(pending), -100, os.fsencode(destination), 2) == 0:
                return
            code = ctypes.get_errno()
            if code not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                raise OSError(code, os.strerror(code), destination)
        destination.rename(previous)
        try:
            pending.rename(destination)
        except BaseException:
            previous.rename(destination)
            raise
        shutil.rmtree(previous)
    finally:
        os.close(descriptor)


def write_profile(root: Path, metadata: dict, datatypes: list[str]) -> None:
    datasets = {}
    for family in ("ce_transfer", "reduction", "control", "overlap"):
        path = root / family / "costs.csv"
        if not path.is_file():
            raise ValueError(f"missing {family} costs")
        datasets[path.relative_to(root).as_posix()] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    backend, = metadata["backends"]
    manifest = dict(metadata, format="cost-profiler-v2", datasets=datasets)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (root / "README.md").write_text(PROFILE_README)
    for datatype in datatypes:
        load_profile_cost_model(root, datatype=datatype, backend=backend)
