"""Unit tests for simd_verify.isa (raw-byte decoding, objdump parsing, policies, dispatch)."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from simd_verify.isa import (
    audit_archive,
    check_dispatch_contract,
    classify_aarch64,
    classify_x86,
    load_policy_toml,
    parse_disassembly,
    run_decoder_self_test,
)


SAMPLE_X86_DISASM = """\
In archive libdemo.a:

base.cpp.o:     file format elf64-x86-64

Disassembly of section .text:

0000000000000000 <demo_select_arch>:
   0:   f3 0f bc c1             tzcnt  %ecx,%eax
   4:   0f 58 c1                addps  %xmm1,%xmm0
   7:   66 0f c5 c0 01          pextrw $0x1,%xmm0,%eax
   c:   c3                      ret

avx2.cpp.o:     file format elf64-x86-64

Disassembly of section .text:

0000000000000000 <demo_kernel_avx2>:
   0:   c4 e2 75 00 c2          vpshufb %ymm2,%ymm1,%ymm0
   5:   c4 e2 7d b8 c1          vfmadd231ps %ymm1,%ymm0,%ymm0
   a:   c5 f8 77                vzeroupper
   d:   c3                      ret

avx512.cpp.o:     file format elf64-x86-64

Disassembly of section .text:

0000000000000000 <demo_kernel_avx512>:
   0:   62 f2 75 48 51 01       vpdpbusds (%rcx),%zmm1,%zmm0
   6:   62 f2 7e 48 11 07       vpmovusdb %zmm0,(%rdi)
   c:   c5 f8 77                vzeroupper
   f:   c3                      ret
"""


class TestISA(unittest.TestCase):
    def test_builtin_decoder_self_test(self) -> None:
        self.assertEqual(run_decoder_self_test(), [])

    def test_raw_evex_overrides_mnemonic_aliases(self) -> None:
        # Even if a disassembler spelled an EVEX.0F.56 opcode strangely, raw bytes flag AVX512DQ.
        got = classify_x86([0x62, 0xF1, 0x7C, 0x48, 0x56, 0xC1], "vunknown", "%zmm1,%zmm0,%zmm0")
        self.assertTrue(got["evex"])
        self.assertTrue(got["avx512dq"])
        self.assertFalse(got["avx512bw"])

    def test_parse_x86_disassembly_and_khash(self) -> None:
        khash1, objs, arch = parse_disassembly(SAMPLE_X86_DISASM, arch="auto")
        self.assertEqual(arch, "x86_64")
        self.assertEqual(set(objs.keys()), {"base.cpp.o", "avx2.cpp.o", "avx512.cpp.o"})
        self.assertEqual(objs["base.cpp.o"].counts["bmi"], 0)
        self.assertEqual(objs["base.cpp.o"].counts["post_sse2"], 0)
        self.assertEqual(objs["base.cpp.o"].counts["avx"], 0)
        self.assertEqual(objs["avx2.cpp.o"].counts["avx2"], 2)
        self.assertEqual(objs["avx2.cpp.o"].counts["fma"], 1)
        self.assertEqual(objs["avx2.cpp.o"].counts["vzeroupper"], 1)
        self.assertEqual(objs["avx2.cpp.o"].counts["legacy_sse"], 0)
        self.assertEqual(objs["avx512.cpp.o"].counts["vnni_evex"], 1)
        self.assertEqual(objs["avx512.cpp.o"].counts["avx512f_vl"], 1)
        self.assertEqual(objs["avx512.cpp.o"].counts["avx512bw"], 0)
        self.assertEqual(objs["avx512.cpp.o"].counts["avx512dq"], 0)

        # Address changes must not perturb K-hash.
        shifted = SAMPLE_X86_DISASM.replace("   a:   c5 f8 77", " 10a:   c5 f8 77")
        khash2, _, _ = parse_disassembly(shifted, arch="auto")
        self.assertEqual(khash1, khash2)

    def test_aarch64_classifier(self) -> None:
        dot = classify_aarch64("sdot.4s", "v0, v1, v2")
        self.assertTrue(dot["neon"])
        self.assertTrue(dot["dotprod"])
        self.assertFalse(dot["i8mm"])

        i8 = classify_aarch64("smmla", "v0.4s, v1.16b, v2.16b")
        self.assertTrue(i8["i8mm"])

        fmla = classify_aarch64("fmla", "v0.4s, v1.4s, v2.4s")
        self.assertTrue(fmla["fp_contract"])

    def test_dispatch_contract_checker(self) -> None:
        good_src = """
        bool detect_impl() {
            if (max_leaf >= 1 && (ecx & (1u << 27)) && (xcr0 & 0x6u)) return true;
            return false;
        }
        """
        reqs = [
            ("OSXSAVE", r"1u\s*<<\s*27"),
            ("XCR0 0x6", r"0x0?6u"),
        ]
        self.assertEqual(
            check_dispatch_contract(good_src, required_patterns=reqs, function_name="detect_impl"),
            [],
        )
        bad_src = "bool detect_impl() { return (ecx & (1u << 28)); }"
        errs = check_dispatch_contract(bad_src, required_patterns=reqs, function_name="detect_impl")
        self.assertEqual(len(errs), 2)

    def test_load_policy_toml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "verify.toml"
            p.write_text(
                '[x86_64]\n[[x86_64.tu]]\ndefault = true\nforbid = ["avx", "evex"]\n',
                encoding="utf-8",
            )
            pol = load_policy_toml(p)
            self.assertEqual(pol["x86_64"]["tu"][0]["forbid"], ["avx", "evex"])

    def test_function_vzeroupper_duplicate_obj_and_demangled_symbol(self) -> None:
        disasm = """\
simd.cpp.o:     file format elf64-x86-64

Disassembly of section .text:

0000000000000000 <void ns::fn<int>(int)>:
   0:   c4 e2 75 00 c2          vpshufb %ymm2,%ymm1,%ymm0
   5:   c3                      ret

simd.cpp.o:     file format elf64-x86-64

Disassembly of section .text:

0000000000000000 <clean_avx2>:
   0:   c4 e2 75 00 c2          vpshufb %ymm2,%ymm1,%ymm0
   5:   c5 f8 77                vzeroupper
   8:   c3                      ret
"""
        _, objs, _ = parse_disassembly(disasm, arch="x86_64")
        self.assertEqual(set(objs.keys()), {"simd.cpp.o", "simd.cpp.o#2"})
        self.assertIn("void ns::fn<int>(int)", objs["simd.cpp.o"].functions)
        self.assertTrue(objs["simd.cpp.o"].functions["void ns::fn<int>(int)"].uses_ymm)
        policy = {"x86_64": {"tu": [{"default": True, "require_vzeroupper_if_ymm": True}]}}
        with mock.patch("simd_verify.isa.run_objdump", return_value=disasm):
            res = audit_archive("dummy.a", policy=policy, arch="x86_64", run_self_test=False)
        self.assertEqual(len(res.errors), 1)
        self.assertIn("void ns::fn<int>(int)", res.errors[0])


if __name__ == "__main__":
    unittest.main()
