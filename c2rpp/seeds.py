"""Deterministic random streams shared across paired methods within a run."""

import hashlib


def derive_seed(run_seed: int, stream: str, index: int = 0) -> int:
    """Derive a reproducible PyTorch seed from a run, purpose and stage or replicate."""
    key = f"{run_seed}:{index}:{stream}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8, person=b"c2rpp.seed.v1").digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)
