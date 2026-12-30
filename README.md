# simd-verify

Unified binary ISA purity, normalized K-hash proof certificate caching, and formal SMT (`Bitwuzla` / `Z3`) verification toolkit for C/C++ SIMD libraries and audio/video kernels.

## Features

- **Zero-dependency core (`isa`, `cache`, `vendor`, `cli`):** pure Python 3.10+ standard library.
- **Raw-byte x86-64 & AArch64 ISA decoder (`simd_verify.isa`):**
  - Works with both GNU `objdump` and LLVM `llvm-objdump`.
  - Distinguishes legacy, VEX (`0xC4`/`0xC5`), and EVEX (`0x62`) encodings from raw bytes.
  - Strictly separates `AVX-512F/VL`, `AVX-512BW`, `AVX-512DQ`, VEX vs EVEX `VNNI`, `FMA`, `BMI1/BMI2` (allowing baseline-compatible `F3 [REX] 0F BC` `rep bsf`/`tzcnt`), `SSE3/SSSE3/SSE4.1/SSE4.2` (including `pextrw` SSE2 vs SSE4.1), legacy SSE ops inside AVX TUs, and `vzeroupper`.
  - Supports AArch64 `NEON`, `dotprod` (`sdot`/`udot`), `i8mm`, and `fp_contract`.
  - Declarative `verify.toml` policy auditing and built-in 26-case raw-byte decoder self-test (`simd-verify self-test`).
- **Incremental K-hash certificate caching (`simd_verify.cache`):**
  - Deterministic SHA-256 fingerprints over normalized disassembly and source files with atomic JSON writes.
- **Formal SMT proof runner (`simd_verify.smt`):**
  - `ProofSuite` enforcing `UNSAT` obligations, mandatory `SAT` mutant refutations, and vacuous-assumption checks.
  - Dual backend: Z3 Python API + optional `bitwuzla` SMT-LIB2 subprocess acceleration for `QF_BV`.
  - Shared SIMD BitVec primitives (`bv_sat_s16`, `bv_sat_s32`, `bv_sat_u16_from_s32`, `bv_sat_u8_from_s16`, `bv_sat_s8_from_s16`, `signed32_magic`) and reusable x86-64 RTCD `CPUID`/`XCR0` `#UD`-freedom verifier.
- **Zero-dependency vendoring (`simd-verify vendor`):**
  - Syncs a byte-for-byte tracked copy (`VENDOR_MANIFEST.json`) into standalone repositories and verifies zero drift with `simd-verify vendor --check`.

## Quick start

```sh
# Install editable
pip install -e ".[z3]"

# Run built-in raw-byte decoder self-test
simd-verify self-test

# Inspect available solvers
simd-verify info

# Audit an archive against a declarative verify.toml policy
simd-verify isa build/libfoo.a --policy tests/verify.toml --objdump llvm-objdump -v

# Vendor into a standalone repository and verify zero drift
simd-verify vendor path/to/repo/tests/_vendor/simd_verify
simd-verify vendor --check path/to/repo/tests/_vendor/simd_verify
```

## Agent Skill

This repository also ships the [`simd-perf`](skills/simd-perf/SKILL.md) skill (`skills/simd-perf/SKILL.md`) covering microarchitectural SIMD optimization, roofline analysis, 64-byte cache-line alignment, RTCD ISA isolation, and the 5-layer validation checklist (guard pages, differential testing, raw-byte ISA purity, K-hash caching, and formal SMT proofs).

## References & Inspiration

- [**`pg83/str`**](https://github.com/pg83/str) — SMT-verified x86-64 SIMD string and memory library (inspired the `Bitwuzla` / `Z3` formal verification workflow, incremental proof-certificate caching, and strict EVEX/AVX-512 verification discipline).

## License

MIT
