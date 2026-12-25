"""Wspólne pliki wag zamrożonych rywali, weryfikowane przez SHA-256."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch


HISTORICAL_WEIGHTS_DIR = "historical_weights"
HISTORICAL_POOL_FORMAT = 1


def checkpoint_asset(checkpoint: Path, name: str) -> Path:
    """Znajdź plik obok checkpointu albo w katalogu przebiegu przy archiwizacji."""
    sibling = checkpoint.parent / name
    if sibling.exists() or checkpoint.parent.parent.name != "archive":
        return sibling
    return checkpoint.parent.parent.parent / name


def _read_weights(path: Path, digest: str) -> bytes:
    try:
        data = path.read_bytes()
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Brak pliku wag historycznego rywala: {path}. "
            "Skopiuj katalog historical_weights razem z checkpointem."
        ) from error
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Uszkodzony plik wag historycznego rywala (niezgodne SHA-256): {path}")
    return data


def _serialize_weights(weights: dict) -> bytes:
    # Ujednolicamy porządek i układ tensorów. Identyczne wagi mają mieć
    # tę samą nazwę niezależnie od workera i wersji składu jego puli.
    canonical = {
        name: tensor.detach().cpu().contiguous().clone()
        for name, tensor in sorted(weights.items())
    }
    buffer = BytesIO()
    torch.save(canonical, buffer)
    return buffer.getvalue()


def store_historical_pools(directory: Path, pools: dict) -> dict:
    """Zamień wagi w migawkach workerów na odwołania do wspólnych plików."""
    directory.mkdir(parents=True, exist_ok=True)
    verified = set()

    def store_weights(weights: dict) -> str:
        data = _serialize_weights(weights)
        digest = sha256(data).hexdigest()
        if digest in verified:
            return digest
        path = directory / f"{digest}.pth"
        if path.exists():
            _read_weights(path, digest)
        else:
            # Najpierw zapisujemy pełny plik wag. Dopiero opublikowany plik
            # wolno uwzględnić w checkpoincie, także przy przerwaniu zapisu.
            with TemporaryDirectory(dir=directory) as tmp:
                staged = Path(tmp) / path.name
                staged.write_bytes(data)
                staged.replace(path)
        verified.add(digest)
        return digest

    manifests = {}
    for group, snapshots in pools.items():
        manifests[group] = []
        for snapshot in snapshots:
            state = torch.load(BytesIO(snapshot), map_location="cpu", weights_only=True)
            members = [(model_id, store_weights(weights)) for model_id, weights in state["members"]]
            manifests[group].append({**state, "members": members})
    return manifests


def load_historical_pools(directory: Path, manifests: dict) -> dict:
    """Zweryfikuj komplet plików i odtwórz migawki oczekiwane przez workery."""
    cache = {}

    def load_weights(digest: str) -> dict:
        if not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None:
            raise ValueError(f"Niepoprawny identyfikator wag historycznego rywala w {directory}: {digest!r}")
        if digest not in cache:
            path = directory / f"{digest}.pth"
            data = _read_weights(path, digest)
            cache[digest] = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
        return cache[digest]

    pools = {}
    for group, states in manifests.items():
        pools[group] = []
        for state in states:
            members = [(model_id, load_weights(digest)) for model_id, digest in state["members"]]
            buffer = BytesIO()
            torch.save({**state, "members": members}, buffer)
            pools[group].append(buffer.getvalue())
    return pools
