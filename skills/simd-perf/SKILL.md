---
name: simd-perf
description: Microarchitectural SIMD optimization, roofline analysis, cache-line alignment, RTCD ISA isolation, and 5-layer validation for x86_64 (SSE2/SSE4.1/AVX2/AVX-VNNI/AVX-512-VNNI) and ARM64 NEON kernels. Use whenever optimizing, auditing, or debugging SIMD code, cache-line splits, or AVX-512/AVX2 regressions.
---

# SIMD Performance, Microarchitecture & Validation Guide

## 1. Roofline First (Never Guess Before Measuring)

Before rewriting any SIMD kernel, measure the **hardware memory ceiling** for the actual working set size on the target CPU:

1. **Measure raw streaming read bandwidth** with a zero-compute loop (`vmovdqa64` + `vpaddq` / `vmovdqa` + `vpaddq`) on the exact working-set size (e.g., 256 KB for L2, 2.8 MB for L3, 64 MB for RAM).
2. **Compute arithmetic intensity** (`ops / byte`):
   - `batch = 1` GEMV on int8 weights has intensity `2 ops / byte`. On Zen 4 (Ryzen 9 7900X), single-core L3 read bandwidth is ~135 GB/s (~20-21 us for 2.8 MB). Both AVX2 and AVX-512-VNNI hit this L3 wall on `batch = 1` once latency stalls are removed.
   - Where wider SIMD wins big (1.7x-20x) is **L1/L2-resident compute** (small dense layers, `rows == 1` dot products, quantization, activations, FFT/DSP) or **higher arithmetic intensity** (`batch >= 4` / GEMM).
3. **Profile per-layer AND full-pipeline**: isolated single-layer loops can fit in L2 (1 MiB) and hide L3 misses that appear when all layers stream back-to-back.

## 2. Microarchitectural Latency & Execution Port Rules

### 2.1 Multi-Accumulator Latency Hiding (Critical for VNNI, FMA, NEON dotprod)

- **VNNI (`vpdpbusds` / `vpdpbusd`) trap**: AVX2 `pmaddubsw + pmaddwd + paddd` only has a **1-cycle** loop-carried dependency on the accumulator (`paddd`). Replacing it with a single-accumulator `vpdpbusds` introduces a **4-5 cycle** fused-MAC dependency chain, making AVX-512-VNNI / AVX-VNNI **up to 2x SLOWER than AVX2**!
- **Rule**: Always use **4+ independent accumulators** (`vy0..vy3`) for `vpdpbusds` (VEX and EVEX), `vfmadd` (4-cycle latency, 2/cycle throughput -> 4+ accumulators needed), and ARM64 `vdotq_s32` (3-cycle latency -> 4 accumulators).
- **Int32 associativity**: Verify headroom against `INT32_MAX` (e.g., `cols <= 2048`, `u <= 254`, `|w| <= 128` -> max `66.6M << 2.14B`), so tree-reducing `((vy0 + vy1) + (vy2 + vy3))` is bit-exact with sequential accumulation.
- **Float32 associativity**: Avoid splitting the reduction axis `j` when bit-exact parity with a reference SIMD path is required; instead widen across independent output rows (`i += 32` or `i += 64` with 4 independent accumulators).

### 2.2 Prefetcher & Stream Discipline

- **Single sequential stream vs strided multi-stream**: When streaming weights from L3 (> L2 size), a **single linear stream** (`w += 128`) maximizes L2/L3 hardware prefetcher accuracy on Zen 4. Splitting into 4 strided streams (`w0, w0+stride, ...`) can drop effective L3 bandwidth by 10-15%.
- **Software `_mm_prefetch`**: Benchmark before keeping; on Zen 4 linear L3 streams, explicit `_mm_prefetch` often *hurts* throughput by 20-30% due to load/AGU port pressure.

### 2.3 AVX-512 Specifics (Zen 4 / Zen 5 / Intel)

- **256-bit EVEX vs 512-bit ZMM**:
  - On Zen 4 (double-pumped 256-bit pipes) and Intel Ice Lake / Tiger Lake (License L2 downclocking on heavy 512-bit), 256-bit EVEX `vpdpbusds` with 4 YMM accumulators matches or beats 512-bit ZMM on L3-bound int8 GEMV, avoids cross-lane `vinserti64x4` overhead, avoids GCC 16 register-allocation spills (`vmovdqa32`/`vmovdqa64` copies in 512-bit `vpdpbusd` loops), and shares identical code with VEX `AVX-VNNI`.
  - Use 512-bit ZMM where it clearly wins: L1/L2-resident float `sgemv` (`rows >= 16/32/64`) and 16-wide float-to-u8 quantization (`_mm512_cvtusepi32_epi8` / `vpmovusdb`).
- **Minimal CPUID footprint**: Stick to `AVX512F + AVX512VL + AVX512_VNNI` (avoid accidental `AVX512BW` / `AVX512DQ` instructions unless CPUID explicitly checks them). Note: on Clang, `-mno-f16c` disables `__AVX512F__`, so omit `-mno-f16c` on AVX-512 TUs.
- **Avoid ZMM store-to-load forwarding stalls and `vgatherdps` traps**: Writing 16x 4-byte scalars into a stack array and immediately loading a 64-byte ZMM stalls store-to-load forwarding (+15 cycles). Likewise, `_mm512_i32gather_ps` (`vgatherdps`) is slow on Zen 4; for irregular upsampling gathers (e.g. compositor blur), keep an 8-wide AVX2 path with direct scalar loads, and use 16-wide ZMM on contiguous / identity-axis fast paths.
- **Always include an 8-wide AVX2 tail in 16/32-wide AVX-512 loops**: On small feature-map widths (e.g., `out_w = 16, 24, 32, 48, 64` with `pad=1` -> `62` safe pixels), falling directly from 16-wide to scalar drops up to 23% of pixels into scalar code.
- **Always inspect `objdump -d`** on both GCC and Clang for the hot loop: watch for redundant `vmovdqa`, stack spills, or legacy SSE instructions inside AVX TUs (AVX-SSE transition stalls).

### 2.4 SSE2 / SSE4.1 / AVX2 / NEON Wins

- **Never leave `rows == 1` dot products scalar**: `sgemv` with `rows == 1, col_stride == 1` is a contiguous dot product; 4x vector FMA/mul-add accumulators give 10-20x speedup across SSE2, AVX2, AVX-512, and NEON.
- **Never leave float-to-int8 quantization scalar with `floor()`**:
  - SSE2/SSE4.1: `_mm_cvtps_epi32` + `_mm_packs_epi32` + `_mm_packus_epi16` + `_mm_storel_epi64` (8 lanes/iter).
  - AVX2: `_mm256_cvtps_epi32` + `_mm256_packus_epi32` + `_mm256_permute4x64_epi64(0xD8)` + `_mm256_packus_epi16`.
  - AVX-512F: `_mm512_cvtps_epi32` + `_mm512_cvtusepi32_epi8` (`vpmovusdb`, 16 lanes/iter; clamp inputs to `[-1, 1]` *before* conversion so `xi >= 0`, otherwise negative int32 wraps to `255` under unsigned saturation).
- **SSE2 byte unpack**: Use `_mm_and_si128(a, _mm_set1_epi16(0x00FF))` (1 `pand`) instead of `slli(8) + srli(8)` (2 shifts).
- **NEON tail safety**: Never write `for (i = 0; i < cols; i += 8)` with `vld1q_f32(&_x[i+4])` without a `i <= cols - 8` guard and scalar tail, or non-multiple-of-8 `cols` will over-read past buffer bounds.

## 3. 64-Byte Cache-Line Alignment (Cross-Compiler)

- **Clang `.rodata` trap**: Clang aligns `.rodata` sections containing large `static const` arrays to **16 bytes** (System V ABI default), which can place all weight arrays at `48 mod 64` -> **100% cache-line split loads** and **~20% L3 bandwidth loss** on AVX2 and AVX-512.
- **Portable fix (GCC + Clang + MSVC)**:
  1. For static weight TUs: wrap/lead `.rodata` with a 64-byte aligned anchor (`__attribute__((aligned(64), used))` / `__declspec(align(64))`), and add `-malign-data=cacheline` via `check_c_compiler_flag` for GCC.
  2. Align hot stack buffers (`x`, `zrh`, `recur`, `tmp`, `cat`) to 64 bytes (`RNN_ALIGN64`).
  3. Always keep `loadu`/`storeu` in kernels so unaligned caller buffers never fault, while aligned buffers execute with zero cache-line splits.
  4. Assert `(uintptr_t)ptr % 64 == 0` in tests (skipping only under ASan, where global redzones intentionally pad globals to 32 bytes).

## 4. Cross-Platform RTCD & 5-Layer Validation Checklist

Every SIMD change must pass all 5 layers on both AVX-512 and non-AVX-512 hosts:

1. **Guard pages (`PROT_NONE` + `PROT_READ` + `0xA5` canaries + NaN poison)**:
   - Test both full API buffers/state AND direct kernel entry points (`sgemv`, `cgemv8x4`, `sparse_cgemv8x4`) on odd/tail shapes (`rows = 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65`) placed flush against trailing `PROT_NONE` pages and at misaligned offsets (`+0, +4, +32, +48`).
2. **Differential numerical test**: Compare all supported backends across silence, impulses, tones, noise, speech, bursts, subnormals, and overdrive; verify multi-threaded determinism.
3. **Binary ISA purity (`objdump -d` raw-byte VEX/EVEX decoder)**:
   - Baseline TU: 0 SSE3/SSSE3/SSE4.1/SSE4.2/AVX/AVX2/FMA/VNNI/EVEX/BMI leaks.
   - Each SIMD TU: only instructions gated by its exact CPUID + XCR0 check (`XCR0[2:1] == 0x6` for AVX2, `XCR0[7:5,2:1] == 0xE6` for AVX-512), 0 legacy SSE ops in AVX TUs, `vzeroupper` present.
   - **EVEX sub-extension separation**: Explicitly distinguish `AVX-512BW` (byte/word EVEX ops like `vpshufb zmm`, `vpmaddubsw zmm`, `vmovdqu8/16`, `kmovd/q`) and `AVX-512DQ` (`vpmullq`, `vfpclass*`, `vrange*`, EVEX `vandps/vorps/vxorps`, `kmovb`) from `AVX-512F+VL` and `AVX-512-VNNI`, enforce `-mno-avx512bw -mno-avx512dq` when CPUID does not check them, and include a built-in `--self-test` feeding synthetic BW/DQ/VNNI instructions into the decoder.
   - **Incremental K-hash proof cache**: Hash normalized assembly of archive members + script source (`K-hash`) to cache ISA/Z3 verification (`[CACHE HIT]` vs `[CACHE MISS]`, 8x-42x faster warm CI runs while any byte change invalidates the cache).
4. **RTCD + Benchmark regression gate**: Verify cold-start thread-safe CPU detection against `/proc/cpuinfo` and interleaved median `CLOCK_PROCESS_CPUTIME_ID` speedup gates on GCC and Clang.
5. **Formal SMT (Z3 BitVec) + Sanitizers**:
   - Prove `UNSAT` equivalence for bit-packing/saturation/tree-reduction tricks AND **RTCD `#UD`-freedom** (model `CPUID` + `XCR0` detection + dispatch over unconstrained symbolic BitVecs, proving no dispatched backend can execute an ungated instruction), with mandatory `SAT` mutant refutations (e.g. missing `OSXSAVE`, `XCR0 0xE6`, `AVX-512VL`, `AVX-512-VNNI`).
   - Run ASan+UBSan and TSan cleanly.
