import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

from experiments.data_integrity import sha256_file, verify_raw_data_from_config


SUPPORTED_PYTHON_MINOR = (3, 9)
PROVENANCE_SCHEMA_VERSION = 1
MANIFEST_SCHEMA_VERSION = 1


def assert_supported_python(version_info=None):
    version_info = version_info or sys.version_info
    actual = (int(version_info.major), int(version_info.minor))
    if actual != SUPPORTED_PYTHON_MINOR:
        expected = ".".join(str(value) for value in SUPPORTED_PYTHON_MINOR)
        found = ".".join(str(value) for value in actual)
        raise RuntimeError(
            f"Formal research runs require CPython {expected}.x; found {found}. "
            "Create the locked environment described in docs/reproducibility.md."
        )


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _canonical_name(name):
    return re.sub(r"[-_.]+", "-", str(name)).lower()


def installed_packages():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "list",
            "--format=json",
            "--disable-pip-version-check",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode == 0:
        try:
            rows = json.loads(completed.stdout)
        except json.JSONDecodeError:
            rows = None
        if rows is not None:
            return sorted(
                ({"name": row["name"], "version": row["version"]} for row in rows),
                key=lambda row: _canonical_name(row["name"]),
            )

    packages = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name") or distribution.name
        if name:
            packages.setdefault(
                _canonical_name(name),
                {"name": name, "version": distribution.version},
            )
    return [packages[name] for name in sorted(packages)]


def git_state(repo_root):
    def run_git(*args):
        completed = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if completed.returncode != 0:
            return None
        return completed.stdout.strip()

    sha = run_git("rev-parse", "HEAD")
    status = run_git("status", "--porcelain=v1", "--untracked-files=all")
    entries = status.splitlines() if status else []
    return {
        "sha": sha,
        "available": sha is not None,
        "dirty": bool(entries) if status is not None else None,
        "status_porcelain": entries,
    }


def _cpu_model():
    model = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "")
    if model:
        return model.strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    return "unknown"


def system_information():
    uname = platform.uname()
    return {
        "os": platform.platform(),
        "system": uname.system,
        "release": uname.release,
        "version": uname.version,
        "machine": uname.machine,
        "cpu_model": _cpu_model(),
        "logical_cpu_count": os.cpu_count(),
    }


def _resolved_config_bytes(config):
    text = yaml.safe_dump(
        config,
        allow_unicode=True,
        default_flow_style=False,
        sort_keys=True,
    )
    return text.encode("utf-8")


def write_output_manifest(results_dir, generated_at=None):
    results_dir = Path(results_dir)
    manifest_path = results_dir / "output_manifest.json"
    files = []
    for path in sorted(results_dir.rglob("*")):
        if not path.is_file() or path == manifest_path:
            continue
        files.append(
            {
                "path": path.relative_to(results_dir).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "algorithm": "sha256",
        "generated_at_utc": generated_at or _utc_now(),
        "manifest_self_included": False,
        "files": files,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


@dataclass
class RunRecorder:
    repo_root: Path
    results_dir: Path
    protocol: str
    config_sha256: str
    raw_data: list
    git: dict
    python: dict
    packages: list
    system: dict
    started_at_utc: str
    started_monotonic: float
    provenance_filename: str = "run_provenance.json"
    extra_start_metadata: dict = field(default_factory=dict)

    def complete(self, run_metadata=None, status="success", error=None):
        finished_at = _utc_now()
        elapsed_seconds = time.perf_counter() - self.started_monotonic
        provenance = {
            "schema_version": PROVENANCE_SCHEMA_VERSION,
            "protocol": self.protocol,
            "status": status,
            "git": self.git,
            "config": {
                "path": "resolved_config.yaml",
                "sha256": self.config_sha256,
            },
            "raw_data": self.raw_data,
            "python": self.python,
            "packages": self.packages,
            "system": self.system,
            "runtime": {
                "started_at_utc": self.started_at_utc,
                "finished_at_utc": finished_at,
                "elapsed_seconds": elapsed_seconds,
            },
            "run_metadata": {
                **self.extra_start_metadata,
                **(run_metadata or {}),
            },
        }
        if error is not None:
            provenance["error"] = str(error)
        provenance_path = self.results_dir / self.provenance_filename
        provenance_path.write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        write_output_manifest(self.results_dir, generated_at=finished_at)
        return provenance


def start_run(
    config,
    repo_root,
    results_dir,
    protocol,
    provenance_filename="run_provenance.json",
    enforce_python=True,
    extra_metadata=None,
):
    if enforce_python:
        assert_supported_python()
    repo_root = Path(repo_root).resolve()
    results_dir = Path(results_dir).resolve()
    captured_git = git_state(repo_root)
    raw_data = verify_raw_data_from_config(config["data"], repo_root)
    packages = installed_packages()
    started_at = _utc_now()
    started_monotonic = time.perf_counter()
    results_dir.mkdir(parents=True, exist_ok=True)

    config_bytes = _resolved_config_bytes(config)
    (results_dir / "resolved_config.yaml").write_bytes(config_bytes)
    return RunRecorder(
        repo_root=repo_root,
        results_dir=results_dir,
        protocol=protocol,
        config_sha256=hashlib.sha256(config_bytes).hexdigest(),
        raw_data=raw_data,
        git=captured_git,
        python={
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        packages=packages,
        system=system_information(),
        started_at_utc=started_at,
        started_monotonic=started_monotonic,
        provenance_filename=provenance_filename,
        extra_start_metadata=extra_metadata or {},
    )
