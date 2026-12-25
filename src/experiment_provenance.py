"""Metadane kodu, ustawień i plików użytych w eksperymencie."""

from contextlib import contextmanager
from hashlib import file_digest, sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import re
import subprocess
from tempfile import TemporaryDirectory

import config
from paths import PROJECT_ROOT


EVALUATION_SETTINGS = (
    "ACTION_SPACE", "OBSERVATION_SIZE", "NUM_PLAYERS", "STARTING_CHIPS", "BIG_BLIND",
    "REWARD_MODE", "PLACEMENT_REWARD_WEIGHT", "EVAL_DEVICE", "EVAL_WORKER_TORCH_THREADS",
    "EVAL_DETERMINISTIC_ALGORITHMS", "EVAL_MAX_ACTIONS_PER_MATCH",
    "EVAL_MAX_HANDS_PER_MATCH", "EVAL_NUM_WORKERS", "MIXED_ACTION_WEIGHTS",
    "PHASE1_OPPONENT_WEIGHTS", "CHECKPOINT_SELECTION_METRIC", "IQN_NUM_COSINES",
    "IQN_SAMPLE_SIZE", "IQN_ONLINE_SAMPLE_SIZE", "IQN_TARGET_SAMPLE_SIZE",
)


def config_snapshot() -> dict:
    return {key: value for key, value in vars(config).items() if key.isupper()}


def evaluation_settings() -> dict:
    return {key: getattr(config, key) for key in EVALUATION_SETTINGS}


@contextmanager
def apply_evaluation_settings(settings: dict):
    if set(settings) != set(EVALUATION_SETTINGS):
        raise ValueError("Raport zawiera inny schemat ustawień ewaluacji.")
    previous = evaluation_settings()
    try:
        for key, value in settings.items():
            setattr(config, key, value)
        yield
    finally:
        for key, value in previous.items():
            setattr(config, key, value)


def runtime_provenance() -> dict:
    def git(*args):
        try:
            completed = subprocess.run(
                ["git", "-C", str(PROJECT_ROOT), *args],
                capture_output=True, text=True, check=True, timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return completed.stdout.strip()

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    dependencies = {}
    requirements = PROJECT_ROOT / "requirements.txt"
    packages = requirements.read_text().splitlines() if requirements.exists() else []
    for line in packages:
        match = re.match(r"[a-zA-Z0-9_.-]+", line.strip())
        if match:
            name = match[0]
            try:
                dependencies[name] = version(name)
            except PackageNotFoundError:
                dependencies[name] = None
    return {
        "git_commit": commit,
        "git_dirty": bool(status) if status is not None else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": dependencies,
    }


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_bytes(data)
        staged.replace(path)


def write_json(path: Path, payload: dict) -> None:
    atomic_write(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"))


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, 'sha256').hexdigest()


def stage_weights(path: Path | None, staging: Path, role: str):
    """Przechwyć dokładnie te bajty, z których ewaluator wczyta model."""
    if path is None:
        return None, None
    try:
        data = path.read_bytes()
    except OSError as error:
        raise RuntimeError(f"Nie udało się wczytać {role}: {path}") from error
    digest = sha256(data).hexdigest()
    staged = staging / f"{digest}.pth"
    if not staged.exists():
        staged.write_bytes(data)
    return staged, {"sha256": digest, "source": str(path), "file": f"weights/{staged.name}"}


def publish_weights(staged: Path, directory: Path, reference: dict) -> None:
    target = directory / reference["file"]
    if not target.exists():
        atomic_write(target, staged.read_bytes())
    if file_sha256(target) != reference["sha256"]:
        raise ValueError(f"Niezgodne SHA-256 zapisanej kopii wag: {target}")


def resolve_weights(report: Path, reference: dict | None) -> Path | None:
    if reference is None:
        return None
    digest = reference["sha256"]
    if not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None:
        raise ValueError("Niepoprawny SHA-256 wag w raporcie.")
    if reference["file"] != f"weights/{digest}.pth":
        raise ValueError("Niepoprawna ścieżka do kopii wag w raporcie.")
    path = report.parent / reference["file"]
    if not path.is_file():
        raise FileNotFoundError(f"Brak kopii ocenianych wag: {path}")
    if file_sha256(path) != digest:
        raise ValueError(f"Niezgodne SHA-256 kopii ocenianych wag: {path}")
    return path
