# Host baselines (D024, D025)

Wall-clock snapshots, not CI gates. Reproduce with `wangbench` /
`wangbench_scalar` / `wangbench_isa` / `wangbench_cblas`. CUDA times
include an explicit `nw_cuda_stream_sync` after the timed launches
(D017: no silent sync). axpy “Gflop/s” counts one flop per element.
D025 reports min/median/p95 over 21 samples and the per-op
`nw_last_dispatch()` kind. `--json FILE` / `--csv FILE` dump the table.

AVX-512 kernels compile when the compiler already defines `__AVX512F__`.
They have no runtime numbers on this aarch64 host.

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

No runtime. Compile-only check remains
`clang --target=x86_64-unknown-linux-gnu -mavx512f -mavx2 -mfma`.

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
cmake -S . -B build-bl-lapack -DCMAKE_BUILD_TYPE=Release -DNUMBERWANG_LAPACK=ON
cmake -S . -B build-bl-cuda -DCMAKE_BUILD_TYPE=Release -DNUMBERWANG_CUDA=ON
```
