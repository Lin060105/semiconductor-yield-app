import csv
import hashlib
import json
from pathlib import Path

import yaml

from experiments.data_integrity import sha256_file


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA_PATH = REPO_ROOT / "schemas" / "research-output-schema.yaml"


class OutputValidationError(ValueError):
    """Raised when a completed research output violates its contract."""


def _sha256_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def _load_schema(schema_path):
    with Path(schema_path).open("r", encoding="utf-8") as handle:
        schema = yaml.safe_load(handle)
    if int(schema.get("schema_version", 0)) != 1:
        raise OutputValidationError("Unsupported research output schema version.")
    return schema


def _csv_columns(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            return set(next(reader))
        except StopIteration as exc:
            raise OutputValidationError(f"CSV output is empty: {path}") from exc


def _validate_manifest(results_dir, manifest, errors):
    if manifest.get("algorithm") != "sha256":
        errors.append("output_manifest.json must use sha256")
    records = manifest.get("files")
    if not isinstance(records, list):
        errors.append("output_manifest.json files must be a list")
        return

    recorded = {}
    for record in records:
        relative = record.get("path")
        if not relative or relative in recorded:
            errors.append(f"invalid or duplicate manifest path: {relative}")
            continue
        recorded[relative] = record

    actual = {
        path.relative_to(results_dir).as_posix(): path
        for path in results_dir.rglob("*")
        if path.is_file() and path.name != "output_manifest.json"
    }
    if set(recorded) != set(actual):
        missing = sorted(set(actual) - set(recorded))
        stale = sorted(set(recorded) - set(actual))
        errors.append(f"manifest file set mismatch; missing={missing}, stale={stale}")
    for relative in sorted(set(recorded) & set(actual)):
        path = actual[relative]
        record = recorded[relative]
        if int(record.get("bytes", -1)) != path.stat().st_size:
            errors.append(f"manifest size mismatch: {relative}")
        if record.get("sha256") != sha256_file(path):
            errors.append(f"manifest sha256 mismatch: {relative}")


def _validate_required_files(results_dir, required_files, errors):
    for relative, required_columns in required_files.items():
        path = results_dir / relative
        if not path.is_file():
            errors.append(f"missing required output: {relative}")
            continue
        if relative.endswith(".csv") and required_columns:
            columns = _csv_columns(path)
            missing_columns = sorted(set(required_columns) - columns)
            if missing_columns:
                errors.append(f"{relative} missing columns: {missing_columns}")


def _validate_provenance(results_dir, provenance, errors):
    if provenance.get("schema_version") != 1:
        errors.append("run_provenance.json schema_version must be 1")
    if provenance.get("status") != "success":
        errors.append("run_provenance.json status must be success")
    git = provenance.get("git", {})
    if not git.get("available") or not git.get("sha"):
        errors.append("run_provenance.json must record an available git SHA")
    if not isinstance(git.get("dirty"), bool):
        errors.append("run_provenance.json git.dirty must be boolean")
    if not provenance.get("packages"):
        errors.append("run_provenance.json packages must contain the full environment")
    raw_data = provenance.get("raw_data", [])
    if len(raw_data) != 2 or not all(record.get("verified") for record in raw_data):
        errors.append("run_provenance.json must contain two verified raw-data records")
    runtime = provenance.get("runtime", {})
    if float(runtime.get("elapsed_seconds", -1)) < 0:
        errors.append("run_provenance.json runtime is invalid")

    resolved_path = results_dir / "resolved_config.yaml"
    if resolved_path.exists():
        actual_config_hash = _sha256_bytes(resolved_path.read_bytes())
        if provenance.get("config", {}).get("sha256") != actual_config_hash:
            errors.append("resolved config hash does not match run_provenance.json")


def validate_output_directory(
    results_dir,
    expected_protocol=None,
    schema_path=DEFAULT_SCHEMA_PATH,
):
    results_dir = Path(results_dir).resolve()
    schema = _load_schema(schema_path)
    errors = []

    provenance_path = results_dir / "run_provenance.json"
    manifest_path = results_dir / "output_manifest.json"
    if not provenance_path.exists():
        raise OutputValidationError(f"Missing run_provenance.json in {results_dir}")
    if not manifest_path.exists():
        raise OutputValidationError(f"Missing output_manifest.json in {results_dir}")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    protocol = provenance.get("protocol")
    if expected_protocol and protocol != expected_protocol:
        errors.append(f"protocol is {protocol!r}, expected {expected_protocol!r}")
    protocol_schema = schema["protocols"].get(protocol)
    if protocol_schema is None:
        errors.append(f"protocol is not declared in schema: {protocol!r}")
        protocol_schema = {"files": {}}

    required_files = {
        **schema.get("common_files", {}),
        **protocol_schema.get("files", {}),
    }
    _validate_required_files(results_dir, required_files, errors)
    _validate_provenance(results_dir, provenance, errors)
    _validate_manifest(results_dir, manifest, errors)
    if errors:
        raise OutputValidationError("; ".join(errors))
    return {
        "protocol": protocol,
        "file_count": len(manifest["files"]),
        "config_sha256": provenance["config"]["sha256"],
        "git_sha": provenance["git"]["sha"],
        "git_dirty": provenance["git"]["dirty"],
    }
