# Decision log

## D001 — Rename in place, no legacy ABI

Numberwang is the numerical substrate. Public symbols use the nw_* namespace; there are no compatibility shims.

## D002 — Repository identity is numberwang.h

GitHub identity and header comments use
https://github.com/StraylightRunMOO/numberwang.h
matching sibling header-only repos (`suspenders.h`, `telnetty.h`, `swizz.h`).
The CMake project and include directory remain `numberwang`.
The GitHub remote is `StraylightRunMOO/numberwang.h`.

## D003 — Keep `sl_*` storage ABI v1

`number_abi.h` stays revision 1 with `sl_*` types and
`STRAYLIGHT_NUMBER_ABI_*` guards for byte-identical embedded copies.
Canonical path is `include/numberwang/number_abi.h`. Numberwang views use
`float` / `double` / `nw_c32` / `nw_c64`.

## D004 — No process-global allocator

Hot-path APIs take caller storage and `nw_workspace`. Optional owning helpers
and a Memento adapter take an explicit allocator argument later.

## D005 — Nonnegative strides first

Negative strides are `NW_UNSUPPORTED` until dedicated bounds tests exist.

## D006 — Experimental modules leave 0.1

`nn`, samplers, sparse/adjacency/transition, GGML storage, PCA/covariance stay
out of the umbrella. Git history is the archive. Relocate after an owner is
chosen.

## D007 — Offline default build

No FetchContent. A local `NUMBERWANG_MEMENTO_SOURCE` may be added to the
include path; it is not required. CBLAS is not declared by hand.

## D008 — Trademark / name collisions recorded, not cleared

Other `numberwang` GitHub projects and crates.io `numberwang` exist in
unrelated languages. BBC/Mitchell and Webb sketch name: review before a
1.0 release. C prefix `nw_` is distinct. Not a blocker for experimental 0.1.

## D009 — Scalar reference is authoritative for semantics

Native kernels later must match the scalar contract within documented
tolerances. Bitwise equality with older implementations is not a goal.

## D010 — P2 overlap checks

Vector–vector aliasing uses exact logical overlap (`nw_strided_overlap`).
Matrix vs matrix/vector uses a bounding storage span (`nw_rect_span_overlap`),
which is conservative for padded disjoint blocks. Exact in-place exceptions
are listed per operation in `docs/contracts.md`. Negative strides remain
`NW_UNSUPPORTED`.

## D011 — Geometry conventions

Right-handed. Active rotation: `q` rotates `v` as `q ⊗ [v,0] ⊗ q*`.
Hamilton product. Storage is xyzw, identity `(0,0,0,1)`. Field layout
matches Lagrange `lg_vec3_t` / `lg_quat_t`; Numberwang does not promise
pointer-cast compatibility.

Composition `mul(a,b)` applies `b` then `a`. Manifold perturbation is
right / body-frame: `q ⊕ δ = q ⊗ Exp(δ)`, `T ⊕ ξ = T Exp(ξ)`. `q` and
`-q` are the same rotation; `nw_so3_log_*` returns the principal vector
with `||ω|| ≤ π` (canonical `w ≥ 0`). Small-angle Exp/Log use a series.
SIMD geometry stays in P9.

## D012 — Differentiation domain policy

Dual numbers are `r + e ε` with `ε² = 0`. Hyper-duals follow Fike &
Alonso: `r + e1 ε1 + e2 ε2 + e12 ε1ε2` with `ε1² = ε2² = 0` and
`ε1ε2 ≠ 0`. Hessian entries come from seeding `e1` on `x_i` and `e2`
on `x_j` (`e1 = e2 = 1` on the diagonal).

Domain: `sqrt` of `r < 0` is `NW_INVALID_ARGUMENT`. `log` of `r <= 0`
is `NW_INVALID_ARGUMENT`. `div` / `inv` of `r == 0` is `NW_NONFINITE`.
`tan` at a cosine zero is `NW_NONFINITE`. `pow` of `r < 0` is
`NW_INVALID_ARGUMENT` (real only). `pow` of `0^0` is
`NW_INVALID_ARGUMENT`; `0^p` for `p < 0` or `0 < p < 1` is
`NW_NONFINITE`. `sqrt(0)` with a nonzero dual part is `NW_NONFINITE`;
a zero dual part is the zero dual. `abs` at 0 sets perturbation parts
to 0. `hypot` at the origin with a nonzero seed is `NW_NONFINITE`.

Differentiation is opt-in via callbacks. Numberwang does not rewrite
arbitrary C. Reverse mode is not in this slice. Complex-step is only
for real-analytic univariate `f64` lifts. No hidden allocation; no
dimension cap copied from Lagrange `LG_STM_MAX_DIM`.

## D013 — ODE integration

Generic `dy/dt = f(t, y)` with explicit callbacks. Single steps are
all-or-nothing on `y`: stages write scratch, then a finite candidate
is copied. `dt == 0` and `n == 0` succeed without calling `f`.
Negative `dt` is valid. `nw_ode_rk4_n_*` commits each successful
step; a later failure leaves the prefix of the trajectory.

Mechanics helpers act on equal-length `x`, `v`, `a`. Frozen-acc
Verlet uses: `x += v dt + ½ a dt²`, `v += a dt`.
Velocity Verlet evaluates acc at the new position with the old `v`.
STM RK4 dual-lifts each column of `Phi` at the RK4 stage points of
the real trajectory. Workspace only; no `LG_ODE_MAX_DIM` /
`LG_STM_MAX_DIM`. Kepler, Wisdom–Holman, DOP853, CR3BP, and Taylor
jets remain Lagrange's.

## D014 — Matrix functions and Krylov

Dense `expm` is Higham scaling-and-squaring Padé, not an eigensolve.
binary32 and c32 use degree 5 (`θ_5 = 2.539398330063230×10⁻¹`);
binary64 and c64 use degree 13 (`θ_13 = 5.371920351148152`). The
coefficients are the true Padé `c_j` with `c_0 = 1`. Integer MATLAB
`b_j` (~6×10¹⁶) destroy binary32 precision.

`F` may alias `A` exactly. Partial overlap is rejected. Nonfinite
1-norm is `NW_NONFINITE`. Padé denominator singularity is `NW_SINGULAR`.
`n == 0` is a no-op. Caller workspace only.

Krylov is matrix-free (`matvec` callbacks) in `f32`/`f64`. Iteration
cap is `NW_NO_CONVERGENCE`. CG reports `NW_NOT_POSITIVE_DEFINITE` when
`pᵀAp <= 0`. GMRES happy breakdown is success if the residual is
small, otherwise `NW_NUMERICAL_BREAKDOWN`. Dense `gemv` wrappers exist
for tests and small systems. `logm` / `sqrtm` / Schur-Parlett wait on
eigen (later).

## D015 — Optimization

Gradient descent, L-BFGS, and Levenberg–Marquardt take explicit
callbacks that return `nw_status`. Caller workspace only; no dimension
cap (R07). `n == 0` is a no-op.

Each accepted step commits a finite `theta`. Rejected trials leave
`theta` unchanged. Iteration cap or a failed Armijo search is
`NW_NO_CONVERGENCE` and keeps the last accepted iterate. Nonfinite
loss, residual, gradient, or Jacobian is `NW_NONFINITE`.

L-BFGS is the two-loop recursion with Armijo backtracking (`c1` in
`(0, 1)`). Curvature `sᵀy <= 0` stores `ρ = 0` (the pair is skipped).
A search direction with `gᵀr <= 0` is `NW_NUMERICAL_BREAKDOWN`.

LM solves `(JᵀJ + λI) δ = −Jᵀr` by dense Cholesky, not normal-equation
QR (the Jacobian is already the residual derivative). `λ` rises on a
rejected step or a non-PD factor and falls on an accepted decrease of
`||r||`. Jacobian layout matches P5: row-major `m × n`.

Older optimizers hid malloc and returned success on
the iteration cap; `optim_lm` was a stub that returned 0. Those are
gone.

## D016 — Backend dispatch (P9A–C)

Scalar C11 remains the semantic reference (D009). Public `nw_*` BLAS
validates the view contract first, then dispatches:

- `NW_BLAS_AUTO` (default): official CBLAS if `NW_HAVE_CBLAS`, the
  layout is BLAS-contiguous (or BLAS1 with positive `inc`), and the
  problem is large enough for that op (`NW_CBLAS_AXPY_MIN` /
  `NW_CBLAS_GEMV_MIN` / `NW_CBLAS_GEMM_MIN`, D025), else ISA
  (NEON / AVX-512 / AVX2) for unit-stride real kernels, else scalar.
- `NW_BLAS_BACKEND=NW_BLAS_SCALAR`: scalar loops only.
- `NW_BLAS_BACKEND=NW_BLAS_ISA`: ISA then scalar. Never calls CBLAS,
  even when `NW_HAVE_CBLAS` is set (D025).
- `NW_BLAS_BACKEND=NW_BLAS_CBLAS`: CBLAS or `NW_UNSUPPORTED`. No
  silent fallback. Size cutoffs do not apply (D025).

CBLAS uses `<cblas.h>` from the provider (R09). Numberwang never
hand-declares `cblas_*` and never calls `openblas_set_num_threads` /
`goto_set_num_threads`. External libraries may allocate internally;
scalar and ISA paths do not. LP64 `blasint` conversion is checked;
oversized dimensions skip CBLAS (AUTO) or return `NW_UNSUPPORTED`
(strict CBLAS).

ISA kernels are compiled only when the compiler already defines the
ISA (`__ARM_NEON` / `__AVX512F__` / `__AVX2__`). Unaligned loads.
No overreads. AVX-512 is selected before AVX2 and uses FMA
(`_mm512_fmadd_*`; AVX-512F includes FMA). AVX2 remainder covers
widths 8–15 (f32) and 4–7 (f64) so small problems do not fall off
the vector path. AVX2 FMA follows `__FMA__`; NEON FMA follows
`__ARM_FEATURE_FMA`. Results match the scalar contract within the
documented BLAS tolerances.

AVX-512 BLAS is P9H (D021). SIMD geometry is P9F (D019). Packing
scratch is P9G (D020). CUDA is P9D (D017). LAPACK is P9E (D018).
The default build stays offline.

## D017 — CUDA adapter (P9D)

CUDA is an optional compiled C-callable adapter (`numberwang::cuda`,
`include/numberwang/cuda.h`). It is not AUTO BLAS dispatch. The
header-only default compiles without CUDA headers; stubs return
`NW_UNSUPPORTED` unless `NW_HAVE_CUDA` is set by linking
`numberwang::cuda`.

Context owns a stream, a cuBLAS handle, and a cuSOLVER handle.
`cublasSetMathMode(CUBLAS_PEDANTIC_MATH)` is set at init so TF32 is
never silent. Caller-selected stream: `nw_cuda_ctx_init(out, stream)`
borrows a non-NULL `cudaStream_t` passed as `void *`, or creates an
owned stream when `stream == NULL`.

Memory domains are explicit: `nw_cuda_malloc` (device),
`nw_cuda_malloc_managed`, `nw_cuda_malloc_host` (pinned), matching
frees. `malloc` / `free` may synchronize. Kernels and
`nw_cuda_memcpy_async` do not. There is no silent host/device copy
and no silent `cudaDeviceSynchronize`.

Submission success is not execution success. cuSOLVER `potrf` writes
a device `info` integer; the caller copies it after `stream_sync` (or
an event that reports done) and maps it with `nw_cuda_potrf_status`.
Inputs, outputs, and workspace stay live until that completion.

First slice: real f32/f64 `axpy`, `scal`, `gemv`, `gemm` on
BLAS-contiguous layouts (col-major `rs==1` or row-major `cs==1`).
Row-major gemm uses the A/B swap. Mixed layouts are
`NW_UNSUPPORTED`. cuSOLVER Cholesky is col-major only; row-major
Cholesky is `NW_UNSUPPORTED` with no silent pack. Host packing
scratch is P9G (D020) and is never applied silently on CUDA.
Complex, batched factorizations, and CUDA packing stay later.

Dimensions must fit in `int`. `n==0` is a no-op. Workspace for
`potrf` is caller-owned device memory queried by
`nw_cuda_chol_work_*`. Too small is `NW_INSUFFICIENT_WORKSPACE`.
Provider init allocations (`cublasCreate`, `cusolverDnCreate`,
stream) happen in `ctx_init`. Jetson shared physical memory does not
remove access, coherence, or scheduling costs. FP64 is
hardware-dependent.

`NW_CAP_CUDA` is `1u<<16`. It is not OR-ed into
`nw_backend_active_caps`; query `nw_cuda_backend_info`. Offline
default is `NUMBERWANG_CUDA=OFF`. CMake 3.18+ when enabled.

## D018 — LAPACK dispatch (P9E)

Dense factorizations stay scalar C11 as the semantic reference.
When `NUMBERWANG_LAPACK` is on, public `nw_chol_factor_*` /
`nw_chol_solve_*` validate first, then dispatch:

- `NW_LAPACK_AUTO` (default): official LAPACKE if the layout is
  BLAS-contiguous and `n >= NW_LAPACK_MIN` (32), else scalar.
- `NW_LAPACK_BACKEND=NW_LAPACK_SCALAR`: scalar only.
- `NW_LAPACK_BACKEND=NW_LAPACK_LAPACK`: LAPACKE or `NW_UNSUPPORTED`.
  No silent fallback.

LAPACKE uses `<lapacke.h>` from the provider. Numberwang never
hand-declares `LAPACKE_*` or Fortran `spotrf_`. `#undef I` after the
include. External LAPACKE may allocate (row-major transpose scratch).
`lapack_int` conversion is checked.

First slice is Cholesky (`potrf` / `potrs`) for f32/f64/c32/c64.
Out-of-place factor copies only the specified triangle so the other
triangle stays untouched (R01 still holds). `n==0` and `nrhs==0` are
no-ops. LU / QR / SVD / lstsq stay scalar; their pivot and workspace
contracts do not match LAPACK 1-based `ipiv` or `geqrf` work without a
dedicated mapping. Provider thread counts are never mutated.

`NW_CAP_LAPACK` is `1u<<17` and is OR-ed into `nw_backend_active_caps`.
It does not change `nw_backend_active_info.kind` (that names the BLAS
preference). Offline default is `NUMBERWANG_LAPACK=OFF`.

## D019 — SIMD geometry (P9F)

Scalar C11 in `geom_gen.h` stays the semantic reference (D011). When
the compiler already defines the ISA (`__ARM_NEON` / `__AVX2__`),
hot `vec3` and `quat` kernels use NEON or AVX2 (SSE `__m128` for
binary32 quaternions). There is no extra CMake option and no new
capability bit; `NW_CAP_ISA` already covers this.

Vec3 is three components. SIMD loads construct a 4-lane register from
`x,y,z` (lane inserts or `setr`) and never 16-byte-load the 12-byte
struct. Quaternions are four components; `vld1q` / `_mm_loadu_ps` /
`_mm256_loadu_pd` of `xyzw` is exact.

Rotate is the Hamilton sandwich `q ⊗ [v,0] ⊗ q*` (same as scalar,
including non-unit q). FMA follows `NW_HAS_FMA`. Results match the
scalar formulae within a few ulps. AVX-512 geometry and AoS batch
kernels stay later; an AVX-512-only build still uses the 128/256-bit
x86 kernels (D021).

## D020 — packing scratch (P9G)

CBLAS and ISA kernels require BLAS-contiguous layout (row-major
`cs==1` with `rs>=cols`, or col-major `rs==1` with `cs>=rows`).
Public `nw_gemm_*` does not take a workspace and does not pack:
strided views stay on the scalar loops. Callers who want a packed
fast path use additive APIs and a caller-owned `nw_workspace`.

`nw_pack_mat_*` copies into tight BLAS-contiguous storage of the
requested layout (`colmajor != 0` → `rs=1`, `cs=rows`; else
`cs=1`, `rs=cols`). If the source is already contiguous in that
layout, `out` aliases `src` and no workspace is consumed. Empty
views pack to empty. `ws == NULL` is `NW_INSUFFICIENT_WORKSPACE`
only when a copy is required. `nw_pack_vec_*` is the unit-stride
vector analogue; `nw_unpack_vec_*` is `nw_copy_*`. Matrix unpack
is `nw_mat_copy_*`.

`nw_gemm_packed_*` packs the original A/B/C (same `trans` is passed
through; the transposed logical matrix is not materialized), then
calls `nw_gemm_*` on the packed views. Layout prefers C if C is
already contiguous, else A, else B, else col-major, so C is packed
only when it is not already BLAS-contiguous in the chosen layout.
Packed C is copied back. Workspace is marked and rewound. `ws ==
NULL` with no packing needed is a plain `nw_gemm_*`. No VLA,
`alloca`, or thread-local buffer. CUDA row-major Cholesky stays
`NW_UNSUPPORTED` (D017).

## D021 — AVX-512 BLAS (P9H)

When the compiler already defines `__AVX512F__`, unit-stride real
BLAS uses 16-wide binary32 and 8-wide binary64 kernels
(`__m512` / `__m512d`). AVX-512 is selected before AVX2. Loads and
stores are unaligned. FMA is always used on this path. A following
AVX2 remainder (`NW_VLEN2`) keeps 8–15 (f32) and 4–7 (f64) on the
vector path; the scalar tail is shorter than one AVX2 vector.

No extra CMake option and no new capability bit; `NW_CAP_ISA`
already covers this. `NW_HAS_AVX512` is set in `config.h` from
`__AVX512F__`. Geometry keeps the 128/256-bit x86 kernels (a single
vec3 is 12 bytes). AVX-512 geometry / masked tails / AVX-512VL
scatter stay later. Unit tests passed on an AVX-512 host
(D026, AMD EPYC 9V74). Performance baselines stay open.

Vector trip counts use `i < n && n - i >= vlen` rather than
`i + vlen <= n`. The addition wraps in `size_t`, and GCC 15
`-Werror=aggressive-loop-optimizations` rejects the inlined
wangbench axpy (`n = 65536`) on x86_64 `-march=native`.

## D022 — live regression catalog and installed package

R01–R14 are asserted in `tests/test_regressions.c`. CTest no longer
inverts a failing placeholder with `WILL_FAIL`.

`find_package(numberwang)` loads `cmake/numberwang-config.cmake.in`.
`numberwang_find_package` installs into a build-tree prefix and
builds `tests/consumer` against `numberwang::numberwang`.

## D023 — complex elementary functions

`nw_c32_*` / `nw_c64_*` transcendentals (`arg`, `sqrt`, `exp`, `log`,
`sin`, `cos`, `pow`) use the C library principal branch, including
signed zero. C copies the `{re,im}` pair through `_Complex` with
`memcpy` (C11 representation); C++ uses `std::complex`. Results are
returned by value with libm NaN/Inf. Dual-number domain statuses
(D012) do not apply. Field arithmetic stays in `scalar.h` and does
not go through `_Complex`. Division uses Smith in the ordinary exponent range and exponent-scaled products at extremes. Finite, nonzero-denominator inputs avoid intermediate overflow; results are not guaranteed correctly rounded. The standard imaginary-unit macro I is not undefined.

## D024 — recorded host baselines

`wangbench` prints host, ISA flags, backend kind/caps, and times
axpy / gemv / gemm / chol. `wangbench_scalar` forces
`NW_BLAS_BACKEND=SCALAR` in the same tree. CUDA numbers, when
`NUMBERWANG_CUDA` is on, time launches plus an explicit stream sync.
Snapshots live in `docs/baselines.md` and are not CTest gates.

## D025 — Register-blocked kernels and calibrated dispatch

Forced backends match D016: `NW_BLAS_ISA` never enters `try_cblas`.
AUTO size cutoffs are per operation (`NW_CBLAS_AXPY_MIN=262144`,
`NW_CBLAS_GEMV_MIN=262144` elements, `NW_CBLAS_GEMM_MIN=96` as a
cube of flops) and do not apply to `NW_BLAS_CBLAS` or
`NW_LAPACK_LAPACK`. `nw_last_dispatch()` records the kernel that
accepted the last BLAS/LAPACK op in this TU.

Row-major ISA GEMM keeps an 8×(2·VLEN) C tile in registers (8×8 on
NEON f32), then 8×VLEN, 4×(2·VLEN), 4×VLEN, then rank-1 remainder.
Row-major ISA GEMV processes four rows at a time with two independent
accumulators per row so the input vector is reused.

`wangbench` times noinline thunks and reports min/median/p95 over
21 samples. `--json FILE` and `--csv FILE` dump the table.
`wangbench_isa` / `wangbench_cblas` force those backends.
Inference-shaped sizes (decode GEMV, M=1/8 GEMM, LoRA, attention
panel) sit next to the square snapshots. Matched CPU/GPU GEMM is
64 and 256. D026 makes a failed verify a nonzero exit.

## D026 — Fatal wangbench, optional-backend CI, thread sweep

`wangbench` compares every kernel's full output to an independent
binary64-accumulation reference *before* the timed loop. Tolerances
are two-sided and scale-aware
(`64 * FLT_EPSILON * (1 + |ref| + scale)`). Cholesky checks
`L Lᵀ` on the stored triangle. CUDA pulls the device buffer and
uses the same compare. Alloc, view, kernel, or compare failure
sets process exit status 1. JSON/CSV carry per-row `ok` and a
top-level `ok`. Helpers live in `benchmarks/bench_check.h` and
are asserted by `numberwang_bench_check`.

CI on `ubuntu-latest` installs `libopenblas-dev` and
`liblapacke-dev` and runs AUTO plus forced CBLAS/ISA/LAPACK
tests, portable and native. A native ASan/UBSan job covers SIMD
memory safety. CUDA and Jetson remain host snapshots, not GitHub
gates. AVX-512 is compile-gated on `__AVX512F__`; GitHub-hosted
runners are not required to expose it.

AVX-512 unit tests passed on an AMD EPYC 9V74 (GCC 14.2, C11,
`-O2 -pedantic -Wall -Wextra -Werror`): forced scalar, AVX2+FMA,
AVX-512+FMA, `-march=native`, and R01–R14. That is correctness
evidence. There is no AVX-512 wangbench baseline yet.

OpenBLAS 1/2/4/6-thread medians and p95 on Jetson Orin live in
`docs/baselines.md`. Numberwang never sets
`OPENBLAS_NUM_THREADS`. Single-thread OpenBLAS does not beat
NEON on axpy, gemv 256, gemm 8/16, or batch-1 decode; it already
wins gemm 256, lora r16, and attn 128×64 at one thread. AUTO
cutoffs stay at D025 (`AXPY_MIN`/`GEMV_MIN` 262144,
`GEMM_MIN` 96). Decode `1×1024×1024` is above the GEMM cube, so
AUTO still selects CBLAS; mixed-load callers who want ISA decode
force `NW_BLAS_ISA` or `OPENBLAS_NUM_THREADS=1`.

`nw_last_dispatch()` stays per-TU thread-local. Cross-worker
telemetry for Reckon/Pigeon is a later API. Decode GEMV, packed
GEMV, persistent weight packing, and reduced-precision kernels
are D027.

## D027 — Skinny GEMM, persistent pack, packed GEMV

ISA GEMM leftover rows after the 8- and 4-row tiles use a 1-row
k-unrolled saxpy (`nw_gemm_row1_row_isa_*`): apply beta once, then
four B rows per C RMW so B streams and C traffic drops 4×. A
j-tiled C panel across k re-reads B at stride n and lost decode
(1.5 vs 3.4 Gflop/s on Orin).

When `n==1`, `nw_gemm_*` calls `nw_gemv_try_isa_*` on column 0 of
effective B and C (not public AUTO `nw_gemv_*`, which would
CBLAS-take large k, and not from inside the giant GEMM ISA
function). Stride mismatch falls through to the GEMM tiles.
`n=2,3` do not reduce to GEMV (`y.stride = C.rs ≠ 1`).

AUTO CBLAS GEMM skips when `min(m,n) < NW_CBLAS_GEMM_SKINNY` (4),
even if the flop cube exceeds `NW_CBLAS_GEMM_MIN`. Strict CBLAS
still takes 2×2. Prompt `8×1024×1024` and square 256 stay CBLAS.

`nw_pack_mat_into_*` aliases a BLAS-contiguous source or copies
into a caller-owned buffer (element count). `nw_gemv_packed_*` is
the GEMV twin of `nw_gemm_packed_*`: pack A row-major unless it is
already col-contiguous, pack strided x/y, then call `nw_gemv_*`.
Existing `nw_gemm_*` / `nw_gemv_*` still do not pack.

`wangbench` keeps `gemm 1×1024 decode` and adds `gemm 1024×1 gemv`.
FP16/BF16/quant, LoRA-specific kernels, and cross-thread telemetry
stay later.

## D028 — Packing contracts, const views, capability-aware skinny

Packed GEMV/GEMM honor `alpha==0` / `beta==0` before packing: they
delegate to `nw_gemv_*` / `nw_gemm_*` when `alpha==0` (no read of
A/x/B), and allocate uninitialized scratch for a strided output
when `beta==0` (no read of C/y). Workspace *query* stays
layout-worst-case and does not take alpha/beta.

`nw_pack_mat_into_*` returns `nw_cmat_*`. A BLAS-contiguous source
is borrowed (`nw_cmat_borrow_packed_*`); otherwise the caller buffer
receives a copy (`nw_pack_cmat_copy_*`). Workspace `nw_pack_mat_*` /
`nw_pack_vec_*` return const views. Writable siblings
`nw_pack_mat_rw_*` / `nw_pack_vec_rw_*` pack C/y. No const-cast of
mapped weights.

AUTO CBLAS GEMM skips `min(m,n) < NW_CBLAS_GEMM_SKINNY` only when
an ISA kernel would accept the call (real f32/f64 with matching
ISA and row-inner, col-inner, or n==1 unit-stride GEMV layout).
Complex, portable scalar, and non-ISA layouts keep CBLAS (subject
to the flop cube). Strict CBLAS and the cutoff value 4 are
unchanged. Transformer-shaped skinny sizes are in `wangbench`;
retuning 4 is a later decision.

Integer quant, fused dequant, LoRA, GGML/storage (D006), and a 0.1 tag
stay later.

## D029 — FP16/BF16 storage and conversion

Numberwang adds storage views and conversion on top of the frozen ABI
dtype IDs (`SL_DTYPE_F16=12`, `SL_DTYPE_BF16=13`). `nw_f16` / `nw_bf16`
alias `sl_f16_bits` / `sl_bf16_bits`. They are raw 16-bit encodings, not
arithmetic types and not `_Float16`.

Scalar codecs in `scalar.h` convert to/from binary32 with IEEE
round-to-nearest-even (signed zero, subnormals, Inf, NaN). `view.h`
instantiates f16/bf16 views via `view_gen.h`. `convert.h` converts
strided vectors and matrices (`nw_convert_f16_to_f32` and siblings);
unit-stride f16↔f32 may use NEON FP16 (`__ARM_FEATURE_FP16_VECTOR_ARITHMETIC`)
or x86 F16C (`__F16C__`). BF16 convert is scalar (no ARMv8.6 BF16 on Orin).
Overlapping byte spans are rejected. No hidden allocation.

Capability bits `NW_CAP_F16` / `NW_CAP_BF16` are always set. Layouts and
dtype IDs in `number_abi.h` are unchanged. There is no f16 GEMM/GEMV, no
CUDA half, no INT8/INT4, and no fused dequant (those stay P2–P5).
Weights stay f16/bf16 in Ballast pages; Numberwang converts into caller
f32 views for existing GEMV/GEMM.

## D030 — INT8 and block INT4 dot products

Quantized inference primitive on frozen ABI integer storage (`sl_i8` /
`sl_u8`). `nw_i8` / `nw_u8` views are ordinary `view_gen` types. Packed
INT4 is a Numberwang layout, not a new `sl_dtype` and not GGML Q4_0:
two's-complement nibbles, low nibble first, `NW_I4_BLOCK` (32) elements
per f32 scale.

Codecs `nw_i8_from_f32` / `nw_f32_from_i8` (symmetric, clamp ±127, RNE),
`nw_u8_from_f32` (scale + zero-point), and `nw_i4_from_f32` (clamp
[-8, 7]) live in `quant.h`. Convert writes caller views. Dot products
`nw_dot_i8_f32`, `nw_dot_u8_f32`, `nw_dot_i4_f32` accumulate in f32 and
skip the quantized operand when the scale is 0. Unit-stride i8/u8 dots
may use NEON. No fused GEMV/GEMM (P3), no GGML (D006), no new ABI IDs.

## D031 — Fused dequant GEMV/GEMM

Quantized weights stay in Ballast pages. Numberwang fuses dequant into
GEMV/GEMM: `y = α op(A_q) x + β y` and `C = α op(A_q) B + β C` with
f32 x/B/C/y. A is `nw_cmat_f16` / `bf16` / `i8` / `u8` / `nw_cmat_i4`.
i8/u8 take a per-tensor scale (u8 also a zero-point). i4 is row-packed
nibbles with one f32 scale per `NW_I4_BLOCK` along each physical row.

No hidden allocation and no full f32 copy of A. `alpha==0` does not
read A (or B). i8/u8 `scale==0` and i4 per-block `scale==0` skip that
quantized storage. `beta==0` is write-only on y/C. CONJ_TRANS equals
TRANS (real). Unit-stride f16/i8/u8 inner products may use NEON (F16C
on x86). No CUDA half, no f16 arithmetic GEMM, no GGML (D006), no LoRA.

## D032 — Quantization contract hardening

Keep D030/D031 types, layouts, signatures, and allocation-free execution.
Fix overflow in i4 ceiling division, scale-byte counts, block tails, and
the full packed/scale span checks in fused GEMM. Writable packed and
scale spans must not overlap, and encoding defines odd-tail padding.

Integer encoders round bounded values ties-to-even rather than consulting
`nearbyintf`'s ambient rounding mode. Binary64 intermediates preserve the
binary32 quotient; u8 compares exact midpoint boundaries to handle
fractional zero-points and tiny offsets. Reject nonfinite/negative scales
and nonfinite zero-points in active status-returning operations before
writing results; scalar codecs have documented fallback values. Reject
nonfinite input to automatic scale derivation. Zero alpha or empty inner
dimension applies beta without reading inputs; zero-scale conversion
and products avoid reading unused quantized storage. Validate the i4
scale spans once per fused operation, not once per dot product.

Tests cover all four rounding modes, invalid metadata with unchanged
outputs, SIZE_MAX counts, full-span aliasing, odd tails, subnormal scales,
and empty reductions. No new dtype IDs or performance claims.

## D033 — Vectorized quantized inference (Kraken)

Unit-stride i8/u8 with f32 activations use compile-time AVX512F, AVX2,
or NEON widened multiply-accumulate, with multiple independent
accumulators and bounded scalar tails. Contiguous, complete 32-code i4
blocks unpack directly into SIMD lanes; the f32 scale is applied after
the block dot (not to every code before multiplying). Other block sizes,
partial blocks, and strided operands retain scalar implementations.
Zero-scale blocks are skipped before loading either operand. This does
not alter any existing storage or activation precision. Floating-point
reduction order can differ between scalar and SIMD.

An explicit second path accepts signed i8 activations:
`nw_dot_i8_i8` gives an exact int64 code dot, and
`nw_gemv_i8_i8_f32` applies caller-provided symmetric scales, alpha and
beta using binary64 before storing f32. No implicit activation quantization
or allocation. AVX512 VNNI uses an exact unsigned-bias correction for the
signed code dot; ARM DOTPROD uses signed SDOT; AVX2 and baseline NEON
use widened integer products; scalar fallback handles arbitrary strides.
Periodic widening of vector totals bounds every int32 lane, and lengths
above INT64_MAX/16384 are rejected for active integer dots. Code -128
is accepted even though the symmetric encoder clamps to [-127,127].

This is compile-time selection, not runtime dispatch, and does not change
`NW_BLAS_BACKEND`. Native binaries must run on compatible hardware.
`wangbench_quant` measures full public GEMV calls with independent
binary64 reference checks, including setup-free prequantized activations.
No GGML layouts, packed activation API, tiled GEMM, or new dtype IDs.

The AVX512 BLAS AVX2 tail now respects the independent FMA target
flag as well; a reduced target (`-mavx512f -mno-fma`) previously
failed to compile on the existing BLAS path.
