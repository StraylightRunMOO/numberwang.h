# numberwang

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Standard](https://img.shields.io/badge/C-11-blue.svg)](https://en.wikipedia.org/wiki/C11_(C_standard_revision))

Header-only C11 numerical substrate: checked views, caller-owned workspace,
explicit precision, no hidden hot-path allocation. The public numerical API uses the nw_* namespace.

https://github.com/StraylightRunMOO/numberwang.h

## Quick start

```c
#define NW_IMPLEMENTATION   /* exactly one TU */
#include "numberwang/numberwang.h"

int main(void) {
    float buf[6] = {1, 2, 3, 4, 5, 6};
    nw_mat_f32 a, at;
    if (nw_mat_f32_from_rowmajor(&a, buf, 2, 3) != NW_THATS_NUMBERWANG) {
        return 1;
    }
    (void)nw_mat_f32_transpose(&a, &at);
    return 0;
}
```

Include only what you need: `"numberwang/view.h"` is a complete view API.

## Layout

```
include/numberwang/
  numberwang.h   umbrella
  config.h       version, attributes, SIMD flags
  status.h       nw_status
  core.h         checked size arithmetic, nw_c32/c64, nw_f16/bf16 aliases
  view.h         const/mutable vec/mat views (f32/f64/c32/c64/f16/bf16/i8/u8)
  convert.h      strided f16/bf16 <-> f32 conversion
  quant.h        INT8 / block INT4 convert, SIMD mixed dots, exact INT8 activation GEMV, fused dequant GEMV/GEMM
  workspace.h    caller-owned bump arena
  backend.h      capability bits (BLAS, factor, geom, AD, ODE, funm, Krylov, optim, ISA, CBLAS, CUDA, LAPACK)
  op.h           trans / uplo / diag / side
  scalar.h       scalar helpers, f16/bf16 codecs, c32/c64 arithmetic and transcendentals
  blas.h         strided BLAS 1/2/3 (scalar / ISA / optional CBLAS)
  cuda.h         optional compiled CUDA adapter (not in the umbrella)
  linalg.h       dense factorizations (chol, LU, QR, lstsq, SVD)
  geom.h         vec3, quat, SO(3)/SE(3), AABB, sphere
  ad.h           dual numbers, hyper-duals, Jacobian, Hessian, FD
  ode.h          Euler, RK2, RK4, Verlet, dual-lifted STM
  funm.h         dense matrix exponential (scaling-and-squaring Padé)
  krylov.h       CG, restarted GMRES, Krylov expmv
  optim.h        GD, L-BFGS, Levenberg–Marquardt
  number_abi.h   frozen Straylight storage ABI v1 (sl_*)
```

## Build

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/examples/ex_basic
./build/benchmarks/wangbench
./build/benchmarks/wangbench_scalar
./build/benchmarks/wangbench_isa
```

| Option | Default | Role |
|---|---|---|
| `NUMBERWANG_BUILD_TESTS` | ON | unit tests |
| `NUMBERWANG_BUILD_BENCHMARKS` | ON | wangbench, wangbench_scalar, wangbench_isa (and wangbench_cblas if CBLAS) |
| `NUMBERWANG_BUILD_EXAMPLES` | ON | `ex_basic` |
| `NUMBERWANG_ENABLE_NATIVE` | ON | host CPU flags on tests/benches only |
| `NUMBERWANG_SANITIZE` | off | `address,undefined` or `thread` |
| `NUMBERWANG_MEMENTO_SOURCE` | | local memento include path; no network fetch |
| `NUMBERWANG_CBLAS` | OFF | system CBLAS via official `cblas.h` (OpenBLAS / Accelerate / MKL) |
| `NUMBERWANG_LAPACK` | OFF | system LAPACKE via official `lapacke.h` (Cholesky dispatch) |
| `NUMBERWANG_CUDA` | OFF | compiled `numberwang::cuda` adapter (cuBLAS / cuSOLVER; CMake 3.18+) |

The public `numberwang` INTERFACE target does not leak warning or native flags.

```cmake
add_subdirectory(numberwang)
target_link_libraries(app PRIVATE numberwang::numberwang)
```

Installed package:

```cmake
find_package(numberwang 0.1 REQUIRED)
target_link_libraries(app PRIVATE numberwang::numberwang)
```

## Status

P0 contracts through P9 ISA / optional CBLAS / optional CUDA / optional
LAPACK Cholesky / SIMD geometry / packing scratch / AVX-512 BLAS are
in tree. Jetson host snapshots and the OpenBLAS thread sweep:
[docs/baselines.md](docs/baselines.md). See [docs/API.md](docs/API.md).

Experimental NN, sampler, sparse and GGML storage modules are not part of the current umbrella.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Straylight Run MOO.
