"""Unit tests for simd_verify.vendor (sync + drift detection)."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from simd_verify.vendor import VENDOR_MODULES, check_vendored, vendor_to


class TestVendor(unittest.TestCase):
    def test_vendor_roundtrip_and_drift_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = pathlib.Path(tmp) / "_vendor" / "simd_verify"
            digests = vendor_to(dest)
            self.assertEqual(set(digests.keys()), set(VENDOR_MODULES))
            self.assertEqual(check_vendored(dest), [])

            # Mutating one vendored file must be detected immediately.
            isa_copy = dest / "isa.py"
            isa_copy.write_text(isa_copy.read_text(encoding="utf-8") + "\n# drift\n", encoding="utf-8")
            errs = check_vendored(dest)
            self.assertEqual(len(errs), 1)
            self.assertIn("drift detected", errs[0])

            # Re-vendoring restores clean state.
            vendor_to(dest)
            self.assertEqual(check_vendored(dest), [])


if __name__ == "__main__":
    unittest.main()
