# Host baselines (D024, D025, D026, D027)

Wall-clock snapshots, not CI gates. Reproduce with `wangbench` /
`wangbench_scalar` / `wangbench_isa` / `wangbench_cblas`. CUDA times
include an explicit `nw_cuda_stream_sync` after the timed launches
(D017: no silent sync). axpy “Gflop/s” counts one flop per element.
D025 reports min/median/p95 over 21 samples and the per-op
`nw_last_dispatch()` kind. D026 verifies full outputs before timing
and exits nonzero on mismatch. `--json FILE` / `--csv FILE` dump the
table including per-row `ok`.

AVX-512 kernels compile when the compiler already defines `__AVX512F__`.
Unit tests passed on an AMD EPYC 9V74 (D026). There is no AVX-512
wangbench snapshot yet. This aarch64 host does not execute them.

## Jetson Orin (2026-12-27)

- Commit: `37209ec` plus this wangbench cut
- Host: aarch64 Cortex-A78AE × 6, Linux 5.15.148-tegra, NEON+FMA
- Compiler: Clang 22.1.3, Release, `-O3 -mcpu=native`
- CBLAS: OpenBLAS 0.3.20 (`NUMBERWANG_CBLAS=ON`)
- LAPACK: liblapacke 3.10 (`NUMBERWANG_LAPACK=ON`, AUTO, `n=64` ≥ `NW_LAPACK_MIN`)
- CUDA: 12.6, device 0 Orin sm_87, 8 GiB (`NUMBERWANG_CUDA=ON`)

### Host BLAS / Cholesky (f32, Gflop/s)

| Kernel | scalar | NEON AUTO | CBLAS AUTO | LAPACK AUTO |
|---|---:|---:|---:|---:|
| axpy n=65536 × 400 | 2.67 | 2.65 | 1.22 | 2.72 |
| gemv n=256 × 400 | 1.64 | 7.57 | 3.32 | 3.32 |
| gemm 8×8 × 20000 | 2.32 | 2.99 | 2.99 | 1.81 |
| gemm 64×64 × 200 | 1.98 | 4.50 | 5.88 | 2.66 |
| chol n=64 × 200 | 2.00 | 2.02 | 1.17 | 2.41 |

8×8 gemm is below `NW_CBLAS_GEMM_MIN=32`, so CBLAS AUTO uses the ISA
kernel (matches NEON). n=64 gemm is above the cutoff. CBLAS axpy at
64k pays provider overhead versus the NEON loop. LAPACK AUTO only
changes Cholesky; that column’s gemm/axpy still go through AUTO BLAS
in a LAPACK-linked binary.

### CUDA (device, f32)

| Kernel | Gflop/s |
|---|---:|
| cuBLAS gemm 256×256 × 200 + stream_sync | 440 |
| cuBLAS axpy n=65536 × 400 + stream_sync | 4.99 |

Host AUTO in the CUDA binary is still NEON (`kind=isa`, caps `0x7fff`).
CUDA is never AUTO BLAS dispatch.

## Jetson Orin D025 (2026-12-27)

Median of 21 samples, noinline thunks, 15W nvpmodel, 6 CPUs, Clang 22.1.3
`-O3 -mcpu=native`. Gflop/s from median latency. ISA is single-thread
NEON. CBLAS is OpenBLAS 0.3.20 at the provider’s default thread pool
(`OPENBLAS_NUM_THREADS` unset).

### Square and inference-shaped (f32)

| Kernel | ISA med Gflop/s | ISA med µs | CBLAS med Gflop/s | AUTO kind |
|---|---:|---:|---:|---|
| axpy 64k | 2.73 | 23.98 | 8.77 | isa |
| gemv 256 | 10.00 | 13.10 | 15.72 | isa |
| gemv 1024 | 7.85 | 267 | 22.89 | cblas |
| gemv 4096 | 4.02 | 8352 | 11.03 | cblas |
| gemm 8×8 | 7.42 | 0.14 | 2.41 | isa |
| gemm 16×16 | 11.52 | 0.71 | 3.24 | isa |
| gemm 64×64 | 12.76 | 41.10 | 13.18 | isa (after `GEMM_MIN=96`) |
| gemm 256×256 | 12.61 | 2660 | 98.98 | cblas |
| gemm 1×1024 decode | 3.65 | 575 | 6.89 | cblas |
| gemm 8×1024 prompt | 10.69 | 1569 | 32.74 | cblas |
| gemm lora r16 | 12.65 | 166 | 29.28 | cblas |
| gemm attn 128×64 | 12.77 | 164 | 42.29 | cblas |
| chol 64 | 1.93 | 45.24 | — | scalar |

Register blocking lifted 64×64 NEON GEMM from 4.50 (D024) to 12.76
Gflop/s. Multi-row GEMV lifted 256 from 7.57 to 10.00. AUTO keeps ISA
for AXPY, GEMV 256, and GEMM ≤64; OpenBLAS takes large GEMM/GEMV.

Matched CPU/GPU GEMM: 64×64 is ~41 µs ISA vs ~37 µs cuBLAS (per-call
stream sync). 256×256 is 12.8 Gflop/s ISA vs 296 Gflop/s cuBLAS
(113 µs with a sync in every sample). D024’s 440 Gflop/s amortized
one sync across 200 launches.

### AVX-512

Compile-only cross check remains
`clang --target=x86_64-unknown-linux-gnu -mavx512f -mavx2 -mfma`.
Runtime unit tests (forced scalar, AVX2+FMA, AVX-512+FMA,
`-march=native`, R01–R14) passed on an AMD EPYC 9V74, GCC 14.2,
C11, `-O2 -pedantic -Wall -Wextra -Werror`. No wangbench numbers
from that host.

## Jetson Orin D026 (2026-12-28)

Same host and 15W nvpmodel as D025. `wangbench` now compares every
output to an independent binary64 reference before the timed loop
and exits 0 only when every row is `ok`. CPU ISA numbers below are
from the CUDA-tree `wangbench` (tighter p95 than a back-to-back ISA
run). OpenBLAS is 0.3.20 with `OPENBLAS_NUM_THREADS` set only in the
environment; Numberwang never calls `openblas_set_num_threads`.

### OpenBLAS thread sweep (forced CBLAS, f32, median Gflop/s)

| Kernel | ISA | OB 1t | OB 2t | OB 4t | OB 6t | ISA med µs | OB 1t µs | OB 6t µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| axpy 64k | 2.77 | 2.72 | 4.85 | 8.03 | 8.83 | 23.67 | 24.06 | 7.42 |
| gemv 256 | 9.54 | 8.43 | 7.86 | 15.47 | 15.61 | 13.74 | 15.56 | 8.39 |
| gemv 1024 | 7.84 | 8.50 | 13.85 | 17.61 | 23.19 | 267 | 247 | 90 |
| gemv 4096 | 4.08 | 4.57 | 9.06 | 11.61 | 11.10 | 8233 | 7337 | 3024 |
| gemm 8×8 | 7.48 | 2.92 | 2.56 | 2.49 | 2.42 | 0.14 | 0.35 | 0.42 |
| gemm 16×16 | 11.52 | 3.78 | 3.30 | 3.27 | 3.22 | 0.71 | 2.17 | 2.54 |
| gemm 64×64 | 12.80 | 13.27 | 13.25 | 13.19 | 13.21 | 40.96 | 39.50 | 39.69 |
| gemm 256×256 | 12.75 | 20.52 | 39.19 | 71.43 | 99.05 | 2631 | 1635 | 339 |
| gemm 1×1024 decode | 3.42 | 2.32 | 4.37 | 7.67 | 6.96 | 612 | 903 | 301 |
| gemm 8×1024 prompt | 11.34 | 11.41 | 21.43 | 28.24 | 33.08 | 1479 | 1471 | 507 |
| gemm lora r16 | 12.69 | 17.56 | 17.07 | 31.38 | 27.98 | 165 | 119 | 75 |
| gemm attn 128×64 | 12.81 | 21.50 | 38.04 | 53.46 | 42.50 | 164 | 98 | 49 |
| chol 64 | 1.95 | 1.94 | 1.94 | 1.93 | 1.93 | 44.84 | 45.10 | 45.29 |

Single-thread OpenBLAS does not beat NEON on axpy, gemv 256, gemm
8/16, or batch-1 decode. It already wins gemm 256, lora r16, and
attn 128×64 at one thread. Extra OpenBLAS threads help large GEMM
and GEMV; they do not help gemm 64 (flat at ~13 Gflop/s) and they
hurt gemm 8/16. AUTO cutoffs stay at D025
(`AXPY_MIN`/`GEMV_MIN` 262144, `GEMM_MIN` 96) so a contended
six-core Jetson keeps decode-sized axpy/gemv/gemm≤64 on ISA.
`1×1024×1024` decode is above the GEMM cube cutoff, so AUTO still
selected CBLAS at D026; mixed-load callers who wanted the ISA
decode path set `NW_BLAS_BACKEND=NW_BLAS_ISA` or
`OPENBLAS_NUM_THREADS=1`. D027 skips CBLAS for `min(m,n) < 4`.

Matched CPU/GPU GEMM (per-call stream sync, verified): 64×64 is
41.0 µs ISA vs 37.5 µs cuBLAS (14.0 Gflop/s). 256×256 is 12.8
Gflop/s ISA vs 291 Gflop/s cuBLAS (115 µs).

## Jetson Orin D027 (2026-12-28)

Same host and 15W nvpmodel as D026. AUTO GEMM skips CBLAS when
`min(m,n) < NW_CBLAS_GEMM_SKINNY` (4). Decode `1×1024×1024` and
`1024×1×1024` are ISA. Prompt `8×1024×1024` and square 256 stay
CBLAS. ISA leftover rows stream B with a 4-unrolled saxpy (a
j-tiled C panel re-read B at stride n and lost decode). `n==1`
calls ISA GEMV from `nw_gemm_*`.

### Skinny GEMM (f32, median)

| Kernel | ISA med Gflop/s | ISA med µs | AUTO med Gflop/s | AUTO kind |
|---|---:|---:|---:|---|
| gemm 1×1024 decode | 7.88 | 266 | 7.20 | isa |
| gemm 1024×1 gemv | 8.02 | 262 | 7.72 | isa |
| gemv 1024 | 8.40 | 250 | 22.91 | cblas |
| gemm 8×1024 prompt | 10.38 | 1616 | 31.59 | cblas |
| gemm 64×64 | 12.81 | 40.9 | 12.76 | isa |
| gemm 256×256 | 12.71 | 2639 | 98.81 | cblas |

Decode ISA is 7.88 Gflop/s vs D026 rank-1 3.42 (2.3×). `n==1` GEMM
matches GEMV (8.02 vs 8.40). AUTO decode is single-thread ISA and
no longer takes the OpenBLAS pool (D026 AUTO was CBLAS at 6.96
Gflop/s / 6 threads or 2.32 / 1 thread).

## Jetson Orin D028 (2026-12-28)

Same host and 15W nvpmodel. AUTO skinny skip is capability-aware:
real f32/f64 with an ISA layout skip CBLAS when `min(m,n) < 4`;
complex and no-ISA builds keep CBLAS. Cutoff stays 4.

### Transformer-shaped skinny GEMM (f32, median)

| Kernel | ISA med Gflop/s | ISA med µs | AUTO med Gflop/s | AUTO kind |
|---|---:|---:|---:|---|
| gemm 1×1024 decode | 7.56 | 277 | 6.75 | isa |
| gemm 1×2048 decode | 5.10 | 1646 | 4.72 | isa |
| gemm 1×4096 decode | 4.37 | 7680 | 4.31 | isa |
| gemm 2×4096 leftover | 4.45 | 15082 | 4.31 | isa |
| gemm 3×4096 leftover | 4.46 | 22590 | 4.44 | isa |
| gemm 4×4096 tile | 2.54 | 52849 | 17.28 | cblas |
| gemm 8×4096 prompt | 3.08 | 87018 | 26.22 | cblas |
| gemm 8×1024 prompt | 10.66 | 1574 | 32.33 | cblas |
| gemm 256×256 | 12.72 | 2637 | 98.73 | cblas |

`m=1,2,3` at 4096 stay ISA (row-1 leftover). `m=4` is the 4-row
tile edge and AUTO takes CBLAS (17 Gflop/s vs ISA 2.54). Do not
retune `NW_CBLAS_GEMM_SKINNY` from the 1024 decode alone; 4 still
matches this host. Packed GEMV/GEMM skip unread operands when
`alpha==0` / `beta==0`. `nw_pack_mat_into_*` returns `nw_cmat_*`.

## Reproduce

```sh
# NEON AUTO + scalar reference binary
cmake -S . -B build-bl-isa -DCMAKE_BUILD_TYPE=Release
cmake --build build-bl-isa --target wangbench wangbench_scalar
./build-bl-isa/benchmarks/wangbench
./build-bl-isa/benchmarks/wangbench_scalar

cmake -S . -B build-bl-cblas -DCMAKE_BUILD_TYPE=Release -DNUMBERWANG_CBLAS=ON
cmake --build build-bl-cblas --target wangbench wangbench_isa wangbench_cblas
./build-bl-cblas/benchmarks/wangbench --json /tmp/nw-auto.json
./build-bl-cblas/benchmarks/wangbench_cblas --json /tmp/nw-cblas.json
for t in 1 2 4 6; do
  OPENBLAS_NUM_THREADS=$t ./build-bl-cblas/benchmarks/wangbench_cblas \
    --json /tmp/nw-cblas-t$t.json
done
cmake -S . -B build-bl-lapack -DCMAKE_BUILD_TYPE=Release -DNUMBERWANG_LAPACK=ON
cmake -S . -B build-bl-cuda -DCMAKE_BUILD_TYPE=Release -DNUMBERWANG_CUDA=ON
```

`wangbench` exits 1 if any kernel fails or any full-output compare
misses. JSON carries top-level `"ok"` and per-row `"ok"`.

### Quantized GEMV benchmark (D033)

`wangbench_quant` tests square 1024 and 4096 GEMV with FP32, INT8,
UINT8, block-32 INT4 and explicit INT8 activation storage. It checks
every output against an independent binary64 reference before timing.
Eleven samples of warmed, repeated public calls report median and
nearest-rank p95; Gop/s counts two operations per weight, and weight
GB/s counts packed codes plus scales (logical bytes, not measured DRAM
traffic). Activations are deliberately exactly representable as signed
i8 / 128, so this checks matched-code arithmetic, not real-model quality.
Setup (including activation quantization) is excluded.

```sh
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DNUMBERWANG_ENABLE_NATIVE=ON
cmake --build build-native --target wangbench_quant
./build-native/benchmarks/wangbench_quant
```

For a before/after comparison against D032, compile the same source
with the old include directory and `-DNW_BENCH_INTEGER=0`. Record
CPU, compiler, ISA flags, and thread affinity with results. Use user
models and measured end-to-end quality before selecting i8 activations.

Local D032 vs D033 run: AMD EPYC 9V74, GCC 14.2.0, C11,
`-O3 -march=native`, pinned to logical CPU 0, one calling thread,
warm repeated GEMV, no external BLAS. 4096 × 4096, median milliseconds:

| Weight × activation | D032 ms | D033 ms | Ratio (D032 / D033) |
|---|---:|---:|---:|
| FP32 × FP32 | 3.885 | 3.167 | 1.23× (unchanged FP32 path; run variation) |
| INT8 × FP32 | 15.680 | 0.750 | 20.9× |
| UINT8 × FP32 | 15.351 | 0.892 | 17.2× |
| INT4 × FP32 | 18.520 | 2.459 | 7.53× |
| INT8 × INT8 (VNNI) | n/a | 0.456 | n/a |

These are host observations, not portable guarantees or model
tokens/second. D033 also measured 0.501 ms for INT8 × INT8 with
`-mavx2 -mfma -mno-avx512f`; both quantized operands were already
available. FP32 varies on the shared host; no new FP32 acceleration
is claimed. ARM/Jetson performance remains to be measured.
