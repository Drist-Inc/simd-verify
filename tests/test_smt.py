"""Unit tests for simd_verify.smt (ProofSuite, BitVec helpers, RTCD #UD-freedom)."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from simd_verify.smt import (
    CPUID1_ECX_AVX,
    CPUID1_ECX_OSXSAVE,
    CPUID7_EBX_AVX2,
    XCR0_AVX_MASK,
    ProofSuite,
    bv_sat_s16,
    bv_sat_u8_from_s16,
    bv_sat_u16_from_s32,
    prove_x86_rtcd_ud_freedom,
    signed32_magic,
)

try:
    import z3

    HAS_Z3 = True
except ImportError:
    HAS_Z3 = False


@unittest.skipUnless(HAS_Z3, "z3-solver not installed")
class TestSMT(unittest.TestCase):
    def test_equivalence_and_mutant(self) -> None:
        suite = ProofSuite(timeout_ms=10_000, verbose=False)
        x = z3.BitVec("x", 16)
        suite.prove_equivalence(
            "packuswb matches manual clamp",
            bv_sat_u8_from_s16(x),
            z3.Extract(7, 0, z3.If(x < 0, z3.BitVecVal(0, 16), z3.If(x > 255, z3.BitVecVal(255, 16), x))),
            mutant=z3.Extract(7, 0, x),
            check_vacuity=False,
        )
        summary = suite.finish()
        self.assertTrue(summary.ok)
        self.assertEqual(len(summary.proved), 1)
        self.assertEqual(len(summary.mutants), 1)

    def test_vacuous_assumptions_detected(self) -> None:
        suite = ProofSuite(timeout_ms=5_000, verbose=False)
        x = z3.BitVec("x", 8)
        with self.assertRaises(RuntimeError):
            suite.prove_unsat(
                "contradictory assumptions",
                x != x + 1,
                assumptions=[z3.UGT(x, 10), z3.ULT(x, 5)],
                check_vacuity=True,
            )

    def test_signed32_magic_exactness(self) -> None:
        suite = ProofSuite(timeout_ms=10_000, verbose=False)
        for d in (3, 7, 10, -5, 255):
            mag, shift, add_sign = signed32_magic(d)
            x, q_hi, q_sh = z3.Ints("x q_hi q_sh")
            two32 = 1 << 32
            two_sh = 1 << shift
            # Exact arithmetic characterization of (int64_t(x) * mag) >> 32 (arithmetic shift right)
            # plus optional +x/-x fixup, >> shift, and + (q < 0 ? 1 : 0).
            q1 = q_hi + (x if add_sign == 1 else (-x if add_sign == -1 else 0))
            q = q_sh + z3.If(q_sh < 0, 1, 0)
            rem = x - q * d
            exact_trunc_div = z3.If(
                x >= 0,
                z3.And(rem >= 0, rem < abs(d)),
                z3.And(rem <= 0, rem > -abs(d)),
            )
            assumptions = [
                x >= -(1 << 31),
                x <= (1 << 31) - 1,
                q_hi * two32 <= x * mag,
                (q_hi + 1) * two32 > x * mag,
                q_sh * two_sh <= q1,
                (q_sh + 1) * two_sh > q1,
            ]
            suite.prove_unsat(f"sdiv32 by {d}", z3.Not(exact_trunc_div), assumptions=assumptions)
        self.assertTrue(suite.finish().ok)

    def test_packusdw_and_sat_s16(self) -> None:
        suite = ProofSuite(timeout_ms=10_000, verbose=False)
        x = z3.BitVec("x", 32)
        suite.prove_unsat(
            "packusdw negative clamps to 0",
            bv_sat_u16_from_s32(x) != 0,
            assumptions=[x < 0],
            check_vacuity=True,
        )
        suite.prove_unsat(
            "sat_s16 preserves in-range values",
            z3.SignExt(16, bv_sat_s16(x)) != x,
            assumptions=[x >= -32768, x <= 32767],
            check_vacuity=True,
        )
        self.assertTrue(suite.finish().ok)

    def test_rtcd_ud_freedom_helper(self) -> None:
        suite = ProofSuite(timeout_ms=10_000, verbose=False)
        BASE, AVX2 = 0, 1

        def select(max_leaf, ecx1, ebx7, ecx7, eax7_1, xcr0, *, drop_xcr0=False):
            has_leaf7 = z3.UGE(max_leaf, z3.BitVecVal(7, 32))
            has_os_avx = (ecx1 & (CPUID1_ECX_OSXSAVE | CPUID1_ECX_AVX)) == (
                CPUID1_ECX_OSXSAVE | CPUID1_ECX_AVX
            )
            xcr0_ok = z3.BoolVal(True) if drop_xcr0 else ((xcr0 & XCR0_AVX_MASK) == XCR0_AVX_MASK)
            avx2_ok = (ebx7 & CPUID7_EBX_AVX2) == CPUID7_EBX_AVX2
            return z3.If(z3.And(has_leaf7, has_os_avx, xcr0_ok, avx2_ok), AVX2, BASE)

        def hw_avx2(max_leaf, ecx1, ebx7, ecx7, eax7_1, xcr0):
            return z3.And(
                z3.UGE(max_leaf, z3.BitVecVal(7, 32)),
                (ecx1 & (CPUID1_ECX_OSXSAVE | CPUID1_ECX_AVX)) == (CPUID1_ECX_OSXSAVE | CPUID1_ECX_AVX),
                (xcr0 & XCR0_AVX_MASK) == XCR0_AVX_MASK,
                (ebx7 & CPUID7_EBX_AVX2) == CPUID7_EBX_AVX2,
            )

        prove_x86_rtcd_ud_freedom(
            suite,
            label="demo_rtcd",
            select_fn=select,
            hardware_reqs={AVX2: hw_avx2},
            mutant_specs=[("drop_xcr0", {"drop_xcr0": True})],
        )
        summary = suite.finish()
        self.assertTrue(summary.ok)
        self.assertEqual(len(summary.mutants), 1)


if __name__ == "__main__":
    unittest.main()
