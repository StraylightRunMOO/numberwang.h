# Numberwang contracts (P0–P9)

Normative for implementation. Public APIs document purpose, shape, precision,
ownership, lifetime, alignment, aliasing, errors, thread safety, and
failure-state guarantees.

## Namespace

- Headers: `numberwang/*.h`, umbrella `numberwang/numberwang.h`
- Functions: `nw_<op>_<prec>`
- Types: `nw_*`
- Macros: `NW_*`
- CMake: `numberwang::numberwang`
- Repository identity: https://github.com/StraylightRunMOO/numberwang.h
- Storage ABI v1 uses `sl_*` and `STRAYLIGHT_NUMBER_ABI_*`


## Precision

`f32` / `f64` / `c32` / `c64` are arithmetic precisions. `c32` is two binary32
components, `c64` two binary64. Public ABI uses `nw_c32` / `nw_c64`
(`sl_complex32` / `sl_complex64`). Do not assume C complex or `std::complex`
layout. Binary32/binary64 properties are required only for features that need
them (`number_abi.h` already checks).

`nw_f16` / `nw_bf16` are storage encodings (`sl_f16_bits` / `sl_bf16_bits`,
raw `uint16_t` IEEE bit patterns). They are not C arithmetic types and are
not `_Float16` / `__fp16`. Views exist so mapped weights can be addressed.
Scalar codecs `nw_f16_from_f32` / `nw_f32_from_f16` /
`nw_bf16_from_f32` / `nw_f32_from_bf16` use IEEE round-to-nearest-even,
including signed zero, subnormals, Inf, and NaN. Strided convert lives in
`convert.h` (`nw_convert_f16_to_f32`, `nw_convert_mat_bf16_to_f32`, ...):
empty is a no-op, shape mismatch is `NW_INVALID_SHAPE`, overlapping byte
spans are `NW_INVALID_ARGUMENT`, no hidden allocation. BLAS, factorizations,
and GEMV/GEMM stay f32/f64/c32/c64 (D029).

**Integer quant (D030).** `nw_i8` / `nw_u8` are `sl_i8` / `sl_u8` views.
Packed INT4 (`nw_cvec_i4`) stores two's-complement nibbles, low first,
with one f32 scale per `block` (default `NW_I4_BLOCK=32`). Encode clamps
i8 to ±127 and i4 to [-8, 7] with round-to-nearest-even. Dots
`nw_dot_i8_f32` / `nw_dot_u8_f32` / `nw_dot_i4_f32` return
`scale * sum(q[i]*x[i])` in f32 (u8 subtracts a zero-point). `scale==0`
writes 0 and does not read q. Empty is 0. Shape mismatch is
`NW_INVALID_SHAPE`. No hidden allocation.

**Quantization validation (D032).** Scales must be finite and nonnegative;
u8 zero-points must be finite (fractional values are supported).
Status-returning integer conversions and products reject invalid active
metadata with `NW_INVALID_ARGUMENT`, before modifying outputs. Scalar
encoders return code 0 for invalid metadata; scalar decoders return NaN.
For valid nonzero scales, NaN input maps to 0 (u8: rounded/clamped
zero-point), infinities saturate, and finite values round to nearest,
ties to even, independently of the caller's rounding mode. A zero scale
encodes to 0 (u8: rounded/clamped zero-point) and decodes to 0 without
reading unused input elements. Deriving a scale from nonfinite input
(`nw_vec_amax_f32`, `nw_i8_scale_f32`, `nw_convert_f32_to_i4`) returns
`NW_NONFINITE` with outputs unchanged. Nonzero finite maxima use a
positive scale even when division would underflow to zero.

I4 sizing helpers use overflow-safe ceiling division; constructors check
required packed bytes and scale elements (including scale byte capacity).
A mutable i4 view requires disjoint packed and scale spans. The encoder
initializes all packed bytes, including the unused high nibble of an odd
tail. `nw_i4_set` modifies one nibble in an initialized byte and preserves
its neighbor. Conversions reject overlapping input/output byte spans,
including for zero scale. Caller owns and keeps all views alive for the
operation; no alignment beyond the represented C type is required.
Inputs and scale metadata must remain stable until the operation returns;
operations are reentrant on disjoint writable storage.

**Fused dequant (D031/D032).** `nw_gemv_f16_f32` / `nw_gemm_i8_f32` /
`nw_gemv_i4_f32` and siblings compute f32 GEMV/GEMM from a reduced-precision
A. No hidden allocation. `alpha==0` does not read A. `scale==0` (i8/u8)
and per-block `scale==0` (i4) skip quantized storage. `beta==0` is
write-only. Shape mismatch is `NW_INVALID_SHAPE`. Overlapping byte spans
are `NW_INVALID_ARGUMENT`; i4 checks the entire packed and scale spans.
Empty output is a no-op; zero contracted dimension or `alpha==0` applies
beta without reading inputs or quantization metadata. Otherwise, i4 scale
metadata is checked once before writing any output. GGML layouts stay D006.

**Complex elementary functions.** `nw_c32_arg` / `nw_c64_arg`, `sqrt`, `exp`,
`log`, `sin`, `cos`, `pow` follow the C library principal branch, including
signed zero (D023). They return values; domain-invalid inputs produce libm
NaN/Inf. Dual-number `sqrt`/`log` of a negative real remain `nw_status`
failures (D012). Field add/sub/mul/div use native `{re,im}`; division uses Smith for ordinary magnitudes and scaled products at extreme magnitudes. They do not go through `_Complex`. C consumers using scalar.h also receive the standard `<complex.h>` imaginary unit `I`.

## Status

`nw_status` in `status.h`. `NW_OK == 0`. `NW_THATS_NUMBERWANG` is `NW_OK`.
No success-on-failure. Rank deficiency is a reported outcome of rank-revealing
algorithms, distinct from failing to solve a full-rank problem. No `assert` as
runtime error handling.

On validation failure, outputs are left unchanged where practical.

## Views

Const and mutable are distinct types. Views never free. Strides are in
elements, not bytes.

Constructors take a backing span (`data`, `n_elem`), a logical origin, and
strides. Reachable offsets are validated with checked arithmetic before the
view is formed.

P0/P1: nonnegative strides only. Negative strides return `NW_UNSUPPORTED`.

Empty views: `n == 0` or `rows == 0` or `cols == 0` may have `data == NULL`
when `n_elem == 0` and `origin == 0`. A zero-length slice of a live buffer may
use `origin == n_elem` (one-past-end). Empty views are never dereferenced.

Writable views reject overlapping logical elements (`NW_INVALID_ARGUMENT`).
Const views may broadcast (stride 0). Exact in-place and partial overlap are
distinct operation-level policies, not constructor defaults.

True transpose swaps `rows/cols` and `rs/cs`. A column is a vector with the
matrix row stride. The diagonal is a vector with stride `rs+cs`.

## Workspace

Caller-owned. `nw_workspace_reserve` returns size and alignment including
padding. Mark/rewind are scoped. No VLA, implicit `alloca`, or process-global
allocator. Alignment is a power of two.

## Backend

`nw_backend_info` is versioned (`NW_BACKEND_ABI_VERSION`, `struct_size`).
`nw_backend_scalar_info` reports the reference algorithm caps, including
`NW_CAP_F16` / `NW_CAP_BF16` for storage conversion (D029) and
`NW_CAP_I8` / `NW_CAP_I4` for quantized dots and fused dequant GEMV/GEMM
(D030/D031).
`nw_backend_active_info` ORs compile-time `NW_CAP_ISA` / `NW_CAP_CBLAS`
and names the preferred kind (D016). Strict CBLAS (`NW_BLAS_BACKEND=
NW_BLAS_CBLAS`) returns `NW_UNSUPPORTED` when a view is not
BLAS-representable, including small problems; AUTO size cutoffs do
not apply (D025). `NW_BLAS_ISA` never calls CBLAS. AUTO falls back
to ISA then scalar. No silent fallback off a requested CBLAS backend.
`nw_last_dispatch()` is the kernel that accepted the last op in this
TU. CUDA is an explicit compiled adapter (D017), not AUTO dispatch;
query `nw_cuda_backend_info`.
Optional LAPACKE (D018) dispatches Cholesky only; it ORs
`NW_CAP_LAPACK` into `nw_backend_active_caps` and does not change
the BLAS kind. SIMD geometry (D019) uses the same compile-time ISA
flags as BLAS; vec3 loads never overread the 12-byte struct.
Packing scratch (D020/D027/D028) is additive: `nw_gemm_packed_*` and
`nw_gemv_packed_*` take a caller `nw_workspace`; `nw_pack_mat_into_*`
returns a const view (borrow if already BLAS-contiguous, else copy
into a caller buffer). Packed GEMV/GEMM honor `alpha==0` / `beta==0`
before packing. `nw_gemm_*` / `nw_gemv_*` never pack. AVX-512 BLAS
(D021) is compile-gated on `__AVX512F__` and uses the same ISA
dispatch. AUTO GEMM skips CBLAS when `min(m,n) < NW_CBLAS_GEMM_SKINNY`
and an ISA kernel would accept the call (D028); strict CBLAS still
takes those shapes. Host snapshots
(`docs/baselines.md`, D024–D028) are wall-clock records from
`wangbench` / `wangbench_scalar` / `wangbench_isa` /
`wangbench_cblas`; they are not CTest gates. `wangbench` itself
exits nonzero on a kernel or full-output verify failure (D026).

## Thread safety

Views and workspaces are not internally synchronized. One mutable workspace
belongs to one caller/thread unless the caller synchronizes externally.
Immutable data may be shared.

## Header-only model

`#define NW_IMPLEMENTATION` in exactly one TU. P0–P9A–C has no out-of-line
symbols. P9D CUDA is an optional compiled TU (`src/cuda/nw_cuda.cu`)
behind `NUMBERWANG_CUDA`; `cuda.h` is not in the umbrella.

## BLAS (P2)

Typed kernels `nw_<op>_<prec>` on views. Scalar C11 is the semantic reference.
`alpha`/`beta` comparisons for the zero and one shortcuts are exact, including
both parts of a complex value.

Operations: `copy`, `fill`, `scal`, `axpy`, `dot`/`dotu`/`dotc`, `nrm2`
(scaled sum of squares), `gemv`, `ger`/`gerc`, `gemm`, `symv`/`syrk` (real),
`hemv`/`herk` (complex; `herk` alpha/beta are real), `trsv`, `trsm`.

`nw_trans`: `NW_NO_TRANS`, `NW_TRANS`, `NW_CONJ_TRANS`. On real types,
`NW_CONJ_TRANS` matches `NW_TRANS`. Hermitian `herk` accepts `NO_TRANS` and
`CONJ_TRANS` only.

Triangular storage is full dense with an `nw_uplo` triangle. The other triangle
is never read. `NW_DIAG_UNIT` does not read the diagonal. Packed triangular
layouts are not provided.

Aliasing: exact in-place is allowed for `axpy`/`scal`/`copy` of the same
vector geometry and for `trsm` overwriting `B`. `gemv`/`gemm`/`ger` reject a
writable output whose storage span overlaps an input. Vector–vector overlap is
logical (two columns of a row-major matrix may `axpy`). Bounding-span checks
on matrices may reject padded but logically disjoint views (`NW_INVALID_ARGUMENT`).

Shape mismatch is `NW_INVALID_SHAPE` and leaves outputs unchanged. `trsm`/`trsv`
may partially overwrite `B`/`x` before returning `NW_SINGULAR` or
`NW_NONFINITE`. A zero-sized dimension is a successful no-op; reductions
write `0`.

`beta==0` does not read the output. `alpha==0` does not read `A`/`x`/`B` for
the product term. Packed GEMV/GEMM obey the same shortcuts (D028).
Scalar and ISA kernels do not allocate. Optional CBLAS
may allocate inside the provider.

Packing (D020/D028): `nw_pack_mat_*` / `nw_pack_vec_*` /
`nw_gemm_packed_*` / `nw_gemv_packed_*` use caller workspace.
Const sources yield const views (`nw_cmat_borrow_packed_*` aliases
BLAS-contiguous storage; `nw_pack_cmat_copy_*` always writes the
caller buffer; `nw_pack_mat_into_*` borrows then copies).
Already-contiguous operands alias and need 0 extra bytes.
`ws == NULL` when a pack is required is `NW_INSUFFICIENT_WORKSPACE`.
Workspace query is layout-worst-case (independent of alpha/beta);
runtime may use less. `n==0` is a no-op. Unpack of a matrix is
`nw_mat_copy_*`.

## CUDA (P9D)

`include/numberwang/cuda.h` is opt-in and not in the umbrella. Link
`numberwang::cuda` (`NUMBERWANG_CUDA`, CMake 3.18+). Without that
link, the header stubs return `NW_UNSUPPORTED`. CUDA is never AUTO
BLAS dispatch (D017).

Context owns a stream, cuBLAS, and cuSOLVER. `CUBLAS_PEDANTIC_MATH`
is set at init. Memory, copies, and sync are explicit. Launch success
is not kernel success: cuSOLVER `info` stays on device until the
caller copies it. Inputs, outputs, and workspace remain live until
`nw_cuda_stream_sync` or an event that reports done. First slice is
real f32/f64 axpy/scal/gemv/gemm on BLAS-contiguous layouts and
col-major Cholesky. Mixed layouts and row-major Cholesky are
`NW_UNSUPPORTED`. `NW_CAP_CUDA` is reported by `nw_cuda_backend_info`,
not `nw_backend_active_info`.

## Dense factorizations (P3)

Typed kernels `nw_<op>_<prec>` on views. Scalar C11 is the semantic reference.
`f32` / `f64` / `c32` / `c64` share one contract. Factorizations allocate only
through a caller `nw_workspace` (or need none). Query helpers
`nw_*_work_*` fill `nw_workspace_need`.

Numerical failure may leave the factored matrix partially overwritten.
Validation failure leaves outputs unchanged where practical.

**Cholesky.** `nw_chol_factor_*`: lower stores `A = L L^H`, upper stores
`A = U^H U`. Only the specified triangle is read and written; the other
triangle is left unchanged. Diagonal imaginary parts are ignored. Exact
in-place (`L` and `A` share data and strides) is valid and reads each
needed entry of `A` before writing `L` (R01). Span overlap that is not
exact in-place is `NW_INVALID_ARGUMENT`. `diag <= 0` is
`NW_NOT_POSITIVE_DEFINITE`; a nonfinite diagonal is `NW_NONFINITE`.
`nw_chol_solve_*` is two `trsm` sweeps. `nw_chol_update_*` is a rank-1
update/downdate of a lower factor (`alpha > 0` update, `alpha < 0`
downdate); upper is `NW_UNSUPPORTED`.

**LU.** `nw_lu_factor_*` is partial pivoting. `ipiv[k]` is the 0-based row
swapped with `k`. An exact zero pivot is `NW_SINGULAR`; a nonfinite pivot
is `NW_NONFINITE`. `nw_lu_solve_*` is square only.

**QR.** `nw_qr_factor_*` is compact Householder (GEQRF): `R` on and above
the diagonal, `v` below with implicit `v[0] = 1`, plus `tau`. It does not
replace reflectors with `Q` and does not fall back to classical
Gram–Schmidt (R05). `nw_qr_apply_*` applies `Q` or `Q^H` from the left;
right apply is `NW_UNSUPPORTED`. On complex types, `NW_TRANS` (without
conjugate) is `NW_UNSUPPORTED`. `nw_qr_factor_pivoted_*` is
Businger–Golub column pivoting; `jpiv[j]` is the original column now at
`j`.

**Least squares.** `nw_lstsq_*` is pivoted QR, not normal equations (R14).
`m >= n` only; `m < n` is `NW_UNSUPPORTED`. `A` is destroyed. The first
`n` rows of `B` receive the basic solution (free variables 0). Rank
deficiency is `NW_RANK_DEFICIENT` with `stats->rank < n` and a solution
still written. `rtol == 0` uses `max(m, n) * eps * max|R_ii|`.

**SVD.** `nw_svd_*` is one-sided Jacobi on the columns of `A`, not an
`A^T A` eigensolve (R13). Optional thin `U` (`m × min(m,n)`) and `V`
(`n × min(m,n)`). Singular values are stored in `s` as real (`imag = 0`
on complex types). `A` is destroyed. Non-convergence after the sweep cap
is `NW_NO_CONVERGENCE`. `V` requires workspace of `n × n` scalars.

**Statuses used.** `NW_INVALID_ARGUMENT`, `NW_INVALID_SHAPE`,
`NW_INSUFFICIENT_WORKSPACE`, `NW_UNSUPPORTED`, `NW_SINGULAR`,
`NW_NOT_POSITIVE_DEFINITE`, `NW_RANK_DEFICIENT`, `NW_NONFINITE`,
`NW_NO_CONVERGENCE`. Never success-on-failure (R11).

LDLT, eigen, `pinv`, condition estimates, right `Q` apply, and
underdetermined (`LQ`) least squares are not in this slice.

## Geometry (P4)

Fixed-size `nw_vec3_*`, `nw_quat_*`, `nw_rigid_*`, `nw_aabb_*`,
`nw_sphere_*` in `geom.h`, `f32` and `f64`. Conventions are D011.

Closed algebraic ops (`add`, `mul`, `rotate`, `cross`, rigid compose)
return values. Operations that can fail (`normalize`, `from_axis_angle`
of a zero axis with nonzero angle, `from_two_vectors` of a zero vector,
`so3_exp/log`, `se3_exp/log`, `slerp`, `aabb_from_points`) take an
out-pointer and return `nw_status`. A zero quaternion or vector to
normalize is `NW_INVALID_ARGUMENT`, not a silent identity.

`nw_so3_exp_*` / `nw_so3_log_*` are the quaternion exponential and
principal logarithm. `nw_se3_exp_*` uses the SO(3) left Jacobian:
`t = J_l(ω) v`. Right perturbation is `nw_quat_*_plus` /
`nw_rigid_*_plus`. Bounding volumes do not allocate.

Vec2/vec4 and SIMD geometry are later (P9).

## Differentiation (P5)

Forward-mode dual numbers, hyper-duals (Fike & Alonso), Jacobians,
Hessians, central finite differences, and univariate complex-step in
`ad.h`. `f32` and `f64`. Conventions are D012.

Closed algebra (`add`, `mul`, `sin`, `cos`, `exp`, `sq`, `abs`) returns
values. Domain-failing ops (`div`, `inv`, `sqrt`, `log`, `pow`, `tan`,
`hypot`, `dual3_norm`) take an out-pointer and return `nw_status`.
`abs` at 0 writes dual / hyper-dual perturbation parts 0.

Maps are explicit callbacks (`nw_dual_map_*`, `nw_real_map_*`,
`nw_hdual_fn_*`). Arbitrary C is not automatically differentiable.
Jacobian `J` is row-major `m × n` with `J[i*n + j] = ∂y_i/∂x_j`.
Hessian `H` is row-major `n × n` and is filled symmetrically.
Gradient is Jacobian with `m = 1`. Directional derivative is one seeded
pass. Complex-step is univariate `f64` of a real-analytic lift
(`nw_c64_univariate_fn`); `y = Re(f(x+ih))`, `dy = Im(f)/h`.

Workspace queries `nw_jacobian_work_*`, `nw_directional_work_*`,
`nw_hessian_work_*`, `nw_fd_jacobian_work_*` fill `nw_workspace_need`.
There is no max-dimension cap. Callback failure is propagated.
Validation failure leaves outputs unchanged where practical; a failing
column or seed may leave `J` / `H` partially overwritten.

Reverse mode is later. STM RK4 is in `ode.h` (P6). Taylor jets of
ODEs stay in Lagrange.

## Integration (P6)

Generic first-order ODE steps and second-order mechanics steps in
`ode.h`, `f32` and `f64`. Conventions are D013.

RHS is `nw_ode_rhs_*`; acc is `nw_ode_acc_*`; dual-lifted RHS is
`nw_ode_dual_rhs_*`. Callbacks return `nw_status`. There is no
max-dimension cap and no hidden allocation (R07).

Fixed-step first-order: `nw_ode_euler_*`, midpoint `nw_ode_rk2_*`,
classic `nw_ode_rk4_*`, and `nw_ode_rk4_n_*` (equal steps). A single
step commits `y` only after every stage succeeds and the candidate is
finite. `dt == 0` or `n == 0` is a successful no-op. Negative `dt`
integrates backward.

Second-order: `nw_ode_kick_*` / `nw_ode_drift_*`, frozen-acc
`nw_ode_verlet_*`, symplectic Euler, and velocity
Verlet (acc at the new position; `a` is in/out).

STM: `nw_ode_stm_eye_*` and `nw_ode_stm_rk4_*` advance `y` and
row-major `Phi` (`n × n`, `Phi[i*n + j] = ∂y_i/∂y0_j`) together via
dual-number columns. A failing column may leave `Phi` partially
written; `y` is unchanged until the whole step succeeds.

DOP853, Kepler/splitting, CR3BP, and Taylor jets stay in Lagrange.

## Matrix functions and Krylov (P7)

Dense `expm` in `funm.h` and matrix-free CG / restarted GMRES / Krylov
`expmv` in `krylov.h`. Conventions are D014.

**expm.** Higham scaling-and-squaring Padé. binary32/c32 use degree 5;
binary64/c64 use degree 13. Coefficients are the true Padé `c_j`
(`c_0 = 1`). Square views only. `A` is not modified. `F` may alias `A`
exactly (same data and strides); partial overlap is `NW_INVALID_ARGUMENT`.
`||A||_1` chooses the scaling `s`. A nonfinite 1-norm is `NW_NONFINITE`.
Padé denominator singularity is `NW_SINGULAR`. `n == 0` is a no-op.
Workspace is seven `n × n` scalar buffers plus `n` pivots.
`logm` / `sqrtm` / Schur-Parlett stay later (need eigen).

**Krylov.** `f32` and `f64`. `matvec(x, y, n, ud)` computes `y = A x`
with distinct `x` and `y`. `n == 0` is a successful no-op. Negative
`rtol` is `NW_INVALID_ARGUMENT`. CG workspace is `3n`. GMRES workspace
is `V` (`n × (m+1)`), `w` (`n`), Hessenberg `(m+1) × m`, Givens, and
the small least-squares vectors. Iteration cap is `NW_NO_CONVERGENCE`.
CG `pᵀAp <= 0` is `NW_NOT_POSITIVE_DEFINITE`. GMRES happy breakdown
succeeds if the residual is small, otherwise `NW_NUMERICAL_BREAKDOWN`.
`expmv` builds a Krylov subspace then calls `nw_expm_*` on the small
Hessenberg. Dense wrappers `nw_cg_mat_*`, `nw_gmres_mat_*`,
`nw_expmv_mat_*` apply `A` via `gemv`.

**Statuses used.** `NW_INVALID_ARGUMENT`, `NW_INVALID_SHAPE`,
`NW_OVERFLOW`, `NW_INSUFFICIENT_WORKSPACE`, `NW_SINGULAR`,
`NW_NOT_POSITIVE_DEFINITE`, `NW_NONFINITE`, `NW_NO_CONVERGENCE`,
`NW_NUMERICAL_BREAKDOWN`, `NW_CALLBACK_FAILED`. Never success-on-failure
(R11).

## Optimization (P8)

Gradient descent, two-loop L-BFGS with Armijo backtracking, and
Levenberg–Marquardt in `optim.h`, `f32` and `f64`. Conventions are D015.

Loss/gradient is `nw_optim_fg_*`. Residual is `nw_optim_residual_*`;
Jacobian is `nw_optim_jacobian_*` (row-major `m × n`,
`J[i*n + j] = ∂r_i/∂θ_j`). Callbacks return `nw_status`. There is no
max-dimension cap and no hidden allocation (R07).

`n == 0` (and LM `m == 0`) is a successful no-op. Each accepted step
commits a finite `theta`; rejected line-search or damping trials do not.
Iteration cap or a fully failed line search is `NW_NO_CONVERGENCE` and
leaves the last accepted iterate. A non-descent L-BFGS direction is
`NW_NUMERICAL_BREAKDOWN`. LM factors `(JᵀJ + λI)` by Cholesky; repeated
failure after raising `λ` is `NW_NOT_POSITIVE_DEFINITE` or
`NW_NO_CONVERGENCE`.

**Statuses used.** `NW_INVALID_ARGUMENT`, `NW_OVERFLOW`,
`NW_INSUFFICIENT_WORKSPACE`, `NW_NOT_POSITIVE_DEFINITE`, `NW_NONFINITE`,
`NW_NO_CONVERGENCE`, `NW_NUMERICAL_BREAKDOWN`, `NW_CALLBACK_FAILED`.
Never success-on-failure (R11).

## Quantized SIMD and integer activations (D033)

Unit-stride i8/u8 × f32 reductions and full 32-element i4 blocks may
use SIMD selected by compiler target. Reduction order and FMA may change
rounding relative to scalar; no bitwise-reproducibility guarantee.
i4 still applies each scale after its block dot; tails never overread.
No new alignment or scratch requirements. The existing f32 activation
APIs do not approximate or requantize x.

`nw_dot_i8_i8(a, b, &sum)` computes the exact signed integer code dot
using int64_t, with no scale. Both views must have matching lengths,
nonnegative strides, and valid storage; inputs may overlap each other.
`sum` must be correctly aligned and disjoint from both inputs. Empty
dot writes zero. Length above INT64_MAX/16384 gives NW_OVERFLOW.
Validation failure leaves sum unchanged.

`nw_gemv_i8_i8_f32(trans, alpha, a, a_scale, x, x_scale, beta, y)`
accepts caller-quantized signed i8 weights and activations, each with a
finite nonnegative symmetric scale. All 256 signed codes are supported.
For active work it computes an exact int64 code dot per output, combines
scales, alpha and beta in binary64, then converts to f32 (values beyond
the finite f32 range map to signed infinity). No hidden quantization,
storage, or allocations. Valid views must be backed by stable caller-owned
storage for the call, with ordinary C alignment and nonnegative strides.
Inputs may alias each other but y may not overlap their byte spans.
Empty output is a no-op; zero alpha/empty contracted dimension applies
beta without reading inputs or validating metadata; otherwise validate
both scales before writing. Zero scale skips both operands. Beta zero is
write-only. CONJ_TRANS equals TRANS. Conservative worst-case int64 length
bound exceeds any practical tensor; failure leaves y unchanged.
Calls are reentrant on disjoint writable storage.

VNNI is used only when built with AVX512F + AVX512VNNI, and ARM SDOT
only with NEON + __ARM_FEATURE_DOTPROD. AVX2, NEON, and scalar fallbacks
remain available. No runtime ISA probing or changes to ABI dtype/layout.
