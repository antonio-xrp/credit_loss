"""Utilidades de linaje reproducible y resolución de rutas sin dependencia de MLflow."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from credit_loss.config import PROJECT_ROOT, AppConfig
from credit_loss.data.ingest import MANIFEST_NAME, DatasetManifest


@dataclass(frozen=True, slots=True)
class GitLineage:
    """Identificación del commit de Git y estado del árbol de trabajo."""

    commit: str
    dirty: bool


@dataclass(frozen=True, slots=True)
class DatasetLineage:
    """Hashes SHA-256 de los CSV brutos y fórmula de targets desde dataset_manifest.json."""

    raw_x_sha256: str | None
    raw_target_sha256: str | None
    target_formula: str | None


def resolve_path(path: Path, base_dir: Path = PROJECT_ROOT) -> Path:
    """Resuelve rutas relativas respecto a la raíz del proyecto."""
    return path if path.is_absolute() else (base_dir / path)


def resolve_tracking_uri(tracking_uri: str, base_dir: Path = PROJECT_ROOT) -> str:
    """Resuelve rutas SQLite relativas respecto a base_dir sin depender del cwd."""
    prefix = "sqlite:///"
    if not tracking_uri.startswith(prefix):
        return tracking_uri
    raw_target = tracking_uri.removeprefix(prefix)
    if not raw_target or raw_target == ":memory:" or raw_target.startswith("/"):
        return tracking_uri
    abs_db = (base_dir / raw_target).resolve()
    abs_db.parent.mkdir(parents=True, exist_ok=True)
    return f"{prefix}{abs_db.as_posix()}"


def resolve_artifact_root_uri(artifact_root: Path, base_dir: Path = PROJECT_ROOT) -> str:
    """Resuelve la carpeta local de artefactos de MLflow como file:// URI."""
    abs_dir = resolve_path(artifact_root, base_dir).resolve()
    abs_dir.mkdir(parents=True, exist_ok=True)
    return abs_dir.as_uri()


def compute_config_sha256(config: AppConfig) -> str:
    """Calcula un hash SHA-256 canónico de la configuración validada."""
    canonical = json.dumps(
        config.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_git_lineage(repo_dir: Path = PROJECT_ROOT) -> GitLineage:
    """Obtiene el SHA del commit HEAD y si existen cambios sin commitear."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if head.returncode != 0:
            return GitLineage(commit="unknown", dirty=False)
        commit = head.stdout.strip() or "unknown"
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else False
        return GitLineage(commit=commit, dirty=dirty)
    except (OSError, subprocess.SubprocessError):
        return GitLineage(commit="unknown", dirty=False)


def load_dataset_lineage(
    config: AppConfig,
    *,
    base_dir: Path = PROJECT_ROOT,
) -> DatasetLineage:
    """Lee los hashes SHA-256 de X.csv y target.csv desde data/interim/dataset_manifest.json."""
    interim_dir = resolve_path(config.paths.interim_dir, base_dir)
    manifest_path = interim_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        return DatasetLineage(raw_x_sha256=None, raw_target_sha256=None, target_formula=None)
    manifest = DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    return DatasetLineage(
        raw_x_sha256=manifest.raw_x_sha256,
        raw_target_sha256=manifest.raw_target_sha256,
        target_formula=manifest.target_formula,
    )
