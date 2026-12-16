"""Wspólne wagi zachowują niezależne składy pul historycznych (#89)."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from training.historical_weight_store import (
    HISTORICAL_WEIGHTS_DIR,
    checkpoint_asset,
    load_historical_pools,
    store_historical_pools,
)


def snapshot(members, next_id, seed):
    buffer = BytesIO()
    torch.save({
        "members": members,
        "next_id": next_id,
        "inference": {"seed": seed},
        "inference_rng": torch.Generator().manual_seed(seed).get_state(),
    }, buffer)
    return buffer.getvalue()


class HistoricalWeightStoreTests(unittest.TestCase):
    def test_partially_shared_pools_preserve_order_metadata_and_save_space(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy, shared = root / "legacy", root / "shared"
            legacy.mkdir()
            shared.mkdir()
            store = shared / HISTORICAL_WEIGHTS_DIR

            # Cztery migawki, z których kolejne checkpointy użyją podzbiorów.
            weights = [
                {"bias": torch.full((16,), float(i)), "weight": torch.full((64, 64), float(i))}
                for i in range(4)
            ]
            for step in range(3):
                pools = {
                    "train": [snapshot([(7, weights[step]), (2, weights[1])], 9, 42)],
                    "test": [snapshot([
                        (3, dict(reversed(list(weights[1].items())))), (4, weights[step + 1])
                    ], 5, 321)],
                }
                manifests = store_historical_pools(store, pools)
                self.assertEqual(manifests["train"][0]["members"][1][1], manifests["test"][0]["members"][0][1])
                old_checkpoint = legacy / f"step_{step}.pth"
                new_checkpoint = shared / f"step_{step}.pth"
                torch.save({"historical_pools": pools}, old_checkpoint)
                torch.save({"historical_pools": manifests}, new_checkpoint)
                restored = load_historical_pools(store, manifests)
                for group in pools:
                    torch.testing.assert_close(
                        torch.load(BytesIO(restored[group][0]), weights_only=True),
                        torch.load(BytesIO(pools[group][0]), weights_only=True),
                    )

            self.assertEqual(len(list(store.glob("*.pth"))), 4)
            old_size = sum(p.stat().st_size for p in legacy.rglob("*.pth"))
            new_size = sum(p.stat().st_size for p in shared.rglob("*.pth"))
            self.assertLess(new_size, old_size * 0.6)
            print(f"Trzy checkpointy testowe z wagami rywali: {old_size} B → {new_size} B")

    def test_missing_and_corrupt_weights_raise_path_specific_errors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = root / HISTORICAL_WEIGHTS_DIR
            pools = {"train": [snapshot([(0, {"weight": torch.ones(3)})], 1, 0)]}
            manifests = store_historical_pools(store, pools)
            path, = store.glob("*.pth")
            good = path.read_bytes()

            archived = root / "archive" / "old_run" / "checkpoint.pth"
            self.assertEqual(checkpoint_asset(archived, HISTORICAL_WEIGHTS_DIR), store)
            path.unlink()
            with self.assertRaisesRegex(FileNotFoundError, path.name):
                load_historical_pools(store, manifests)
            path.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, path.name):
                load_historical_pools(store, manifests)
