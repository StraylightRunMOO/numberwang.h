# Host baselines (D024)

Wall-clock snapshots, not CI gates. Reproduce with `wangbench` /
`wangbench_scalar`. CUDA times include an explicit `nw_cuda_stream_sync`
after the timed launches (D017: no silent sync). axpy “Gflop/s” counts
one flop per element.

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
cmake -S . -B build-bl-lapack -DCMAKE_BUILD_TYPE=Release -DNUMBERWANG_LAPACK=ON
cmake -S . -B build-bl-cuda -DCMAKE_BUILD_TYPE=Release -DNUMBERWANG_CUDA=ON
```
