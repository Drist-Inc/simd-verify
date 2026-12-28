"""Unit tests for simd_verify.cache."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from simd_verify.cache import (
    ProofCache,
    compute_sources_khash,
    file_sha256,
    make_cache_key,
)


class TestCache(unittest.TestCase):
    def test_atomic_roundtrip_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = ProofCache(tmp, "unit")
            key = make_cache_key("ns", "a", "b")
            self.assertIsNone(cache.load(key))
            cache.save(key, {"khash": "deadbeef", "proofs": 3})
            loaded = cache.load(key)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded["status"], "PASS")
            self.assertEqual(loaded["proofs"], 3)

            other_key = make_cache_key("ns", "a", "c")
            self.assertIsNone(cache.load(other_key))

    def test_sources_khash_changes_on_edit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            f = root / "kernel.c"
            f.write_text("int f(int x) { return x + 1; }\n", encoding="utf-8")
            h1 = compute_sources_khash(root, ["kernel.c"])
            self.assertEqual(len(file_sha256(f)), 64)
            f.write_text("int f(int x) { return x + 2; }\n", encoding="utf-8")
            h2 = compute_sources_khash(root, ["kernel.c"])
            self.assertNotEqual(h1, h2)


if __name__ == "__main__":
    unittest.main()
