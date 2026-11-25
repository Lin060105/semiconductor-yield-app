import hashlib
from pathlib import Path

import yaml


class DataIntegrityError(ValueError):
    """Raised when configured research inputs do not match their metadata."""


def sha256_file(path, chunk_size=1024 * 1024):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_dataset_metadata(metadata_path):
    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Dataset metadata not found: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = yaml.safe_load(handle)
    if not isinstance(metadata, dict) or not isinstance(metadata.get("files"), dict):
        raise DataIntegrityError(f"Dataset metadata has no files mapping: {metadata_path}")
    return metadata


def _resolve(repo_root, configured_path):
    path = Path(configured_path)
    return path.resolve() if path.is_absolute() else (Path(repo_root) / path).resolve()


def verify_raw_data_from_config(data_config, repo_root):
    if data_config.get("source") != "raw_secom":
        return []
    if not bool(data_config.get("verify_sha256", False)):
        raise DataIntegrityError("Formal raw_secom configs must set verify_sha256: true.")

    metadata_path = _resolve(repo_root, data_config["metadata_path"])
    metadata = load_dataset_metadata(metadata_path)
    configured = {
        "features": _resolve(repo_root, data_config["raw_features_path"]),
        "labels": _resolve(repo_root, data_config["raw_labels_path"]),
    }
    records = []
    for role, path in configured.items():
        entry = metadata["files"].get(role)
        if not isinstance(entry, dict):
            raise DataIntegrityError(f"Dataset metadata is missing the {role} file entry.")
        metadata_local_path = _resolve(repo_root, entry["local_path"])
        if path != metadata_local_path:
            raise DataIntegrityError(
                f"Configured {role} path {path} does not match metadata path {metadata_local_path}."
            )
        if not path.exists():
            raise FileNotFoundError(f"Raw SECOM {role} file not found: {path}")

        actual_size = path.stat().st_size
        actual_hash = sha256_file(path)
        variants = entry.get("accepted_variants") or [
            {
                "name": "metadata_primary",
                "bytes": entry["bytes"],
                "sha256": entry["sha256"],
            }
        ]
        matched_variant = next(
            (
                variant
                for variant in variants
                if actual_size == int(variant["bytes"])
                and actual_hash == str(variant["sha256"]).lower()
            ),
            None,
        )
        if matched_variant is None:
            expected = ", ".join(
                f"{variant['name']}={variant['bytes']} bytes/{variant['sha256']}"
                for variant in variants
            )
            raise DataIntegrityError(
                f"Raw SECOM {role} verification failed: accepted {expected}; "
                f"got {actual_size} bytes/{actual_hash}."
            )
        records.append(
            {
                "role": role,
                "source_name": entry["source_name"],
                "path": Path(entry["local_path"]).as_posix(),
                "bytes": actual_size,
                "sha256": actual_hash,
                "variant": matched_variant["name"],
                "verified": True,
            }
        )
    return records
