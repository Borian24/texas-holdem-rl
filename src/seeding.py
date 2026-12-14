import hashlib
import json


SEED_SCHEME_VERSION = 1


def derive_seed(domain: str, *parts: int | str) -> int:
    key = [SEED_SCHEME_VERSION, domain, *parts]
    encoded = json.dumps(key, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    digest = hashlib.blake2b(encoded, digest_size=8).digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)