# Symbol inventory

Pinned baseline: tag `mathbits-0.1.0-experimental` = commit
`c15c14d1f83d232bb6178c940ba49ed86b0e5d59`. License: MIT, Copyright 2026
Straylight Run MOO. No third-party numerical source was vendored in that tree.

Classification: **retain** (keep semantics, new `nw_` names), **rewrite**
(same problem, new contract), **relocate** (belongs in a sibling), **remove**
(drop from Numberwang 0.1; git history is the archive).

## Shared storage ABI — retain

| Symbol | Path | Notes |
|---|---|---|
| `mb_*` scalars, `mb_complex32/64`, `mb_u128`/`mb_i128`, `mb_ratio64`, `mb_dtype`, `mb_dtype_size` | `number_abi.h` | Frozen ABI v1. Canonical path is now `include/numberwang/number_abi.h`. Guards stay `MATHBITS_NUMBER_ABI_*`. |
| `nw_c32`, `nw_c64`, `nw_f32`, `nw_f64` | `core.h` | Aliases of `mb_complex32` / `mb_complex64` / `mb_f32` / `mb_f64`. `c32` means two binary32 components. |

## Config / attributes — rewrite

`MATHBITS_VERSION_*`, `MATHBITS_ARCH_*`, `MATHBITS_HAS_AVX*`, `MATHBITS_HAS_NEON`,
`MATHBITS_INLINE`, `MATHBITS_RESTRICT`, `MATHBITS_PASTE*`, `MATHBITS_ALIGN` →
`NW_*` in `config.h`. SIMD headers are not included from `config.h`.

## Allocator — remove (hot path)

`mathbits_allocator_t`, `mathbits_set_alloc`, `mathbits_get_alloc`,
`mathbits_malloc`/`realloc`/`free`, `mathbits_aligned_*`, memento binding.
Replaced by caller-owned `nw_workspace`. Optional owning buffers + Memento
adapter are later and take an explicit allocator argument.

## Scalar helpers — rewrite

`num_*`, `MATHBITS_PI` and friends → `nw_*` / `NW_*` in `scalar.h`.

## Fixed-size vectors — rewrite (later P1/P2)

Generated `vec2f/3f/4f/2d/3d/4d`: `new`, `zero`, `one`, `splat`, `add`, `sub`,
`mul`, `scale`, `neg`, `mad`, `dot`, `sum`, `norm`, `norm_sq`, `norm_inf`,
`min`/`max`/`clamp`, `eq`, `lerp`, `normalize`, `cross`/`reflect`/`project` (3).
Swizzles `vec3f_xy` etc. `VEC_XY` macros: remove. SoA `vec3f_batch`: rewrite
under P2 batch layouts.

## Dynamic vectors — rewrite

`vec_f`/`vec_d` (no stride) → `nw_vec_*` / `nw_cvec_*` with element stride.
`vec_view`, `vec_alloc`/`free`, `vec_fill`, `vec_copy`, `vec_dot`, `vec_axpy`,
`vec_scale`, `vec_norm*`, `vec_sum`, `vec_min`/`max`, `vec_one_hot` (allocating).
`MATHBITS_FVEC_STACK`: remove (no VLA / implicit stack policy).

## Fixed-size matrices — rewrite (later)

Generated `mat2f/3f/4f` and `d`: `zero`, `identity`, `new`, `add`, `muls`,
`mul`, `mul_vec`, `transpose`, `inverse` (tiny), `trace`.

## Dynamic matrices — rewrite

`mat_f`/`mat_d` (`ld` row stride only) → `nw_mat_*` / `nw_cmat_*` with `rs`/`cs`.
`mat_view`, `mat_alloc`/`free`, `mat_get`/`set`, `mat_fill`, `mat_set_identity`,
`mat_row`, `mat_col_copy_view` (**false column**, R03), `mat_diagonal` (**false
diag**, R04), `mat_transpose_view` (**false transpose**, R02), `mat_transpose`,
`mat_block`, `mat_add_inplace` (silent min truncation, R06), `mat_scale_inplace`,
`mat_mul_elementwise`, `mat_trace`, `mat_norm_*`, `mat_center_columns`,
`mat_gemv` (beta=0 NaN, R10), `mat_gemm`, `mat_gemv_residual_norm` (hidden
alloc for n>256, R07).

Hand-declared `cblas_sgemm` (R09): **removed**. Official `<cblas.h>` only when
`NUMBERWANG_CBLAS` is ON. Optional CUDA adapter (`cuda.h`, `numberwang::cuda`)
is `NUMBERWANG_CUDA`; it is not AUTO BLAS. Optional LAPACKE
(`NUMBERWANG_LAPACK`, official `lapacke.h`) dispatches Cholesky.

P2 rewrite in `blas.h`: `nw_copy_*`, `nw_fill_*`, `nw_scal_*`, `nw_axpy_*`,
`nw_dot*`/`nw_dotu_*`/`nw_dotc_*`, `nw_nrm2_*`, `nw_gemv_*`, `nw_ger_*`/`nw_gerc_*`,
`nw_gemm_*`, `nw_symv_*`/`nw_syrk_*`, `nw_hemv_*`/`nw_herk_*`, `nw_trsv_*`,
`nw_trsm_*`, `nw_mat_copy_*`/`nw_mat_fill_*`. P9G packing (D020):
`nw_cmat_blas_contiguous_*`, `nw_pack_mat_*`/`nw_pack_mat_work_*`,
`nw_pack_vec_*`/`nw_pack_vec_work_*`, `nw_unpack_vec_*`,
`nw_gemm_pack_work_*`, `nw_gemm_packed_work_*`, `nw_gemm_packed_*`.
P9H AVX-512 (D021) in `detail/blas_isa_gen.h` when `__AVX512F__`.
Fixed-size vec2/3/4 kernels remain later. Catalog R01–R14 is
`tests/test_regressions.c` (D022). Installed CMake package is
`find_package(numberwang)`.

## Complex arithmetic — rewrite (P2 scalars)

`mb_c32_*` / `mb_c64_*` in `complex_ops.h`: field arithmetic and
elementary transcedentals are `nw_c32_*` / `nw_c64_*` in `scalar.h`
(`arg`, `sqrt`, `exp`, `log`, `sin`, `cos`, `pow`; D023). BLAS uses
the field helpers. Packed complex kernels from the old header stay
out of the umbrella.

## Factorizations — rewrite (P3)

P3 in `linalg.h`: `nw_chol_factor/solve/update_*`, `nw_lu_factor/solve_*`,
`nw_qr_factor/apply/factor_pivoted_*`, `nw_lstsq_*`, `nw_svd_*`, plus
`nw_*_work_*` queries. `f32`/`f64`/`c32`/`c64`.

| Symbol | Action |
|---|---|
| `linalg_cholesky` | rewrite; R01 aliasing (`nw_chol_factor_*`) |
| `linalg_solve_triangular` | rewrite as P2 `trsm` / `chol_solve` / `lu_solve` |
| `linalg_qr` | rewrite compact Householder; R05 (`nw_qr_factor_*`) |
| `linalg_solve` | rewrite pivoted LU; no hidden malloc R07 |
| `linalg_lstsq` / `linalg_ols` | rewrite via pivoted QR; R14 |
| `linalg_ridge` | relocate/optim later |
| `linalg_syev` | later; iteration cap / `NW_NO_CONVERGENCE` |
| `linalg_svd` | rewrite; one-sided Jacobi R13 |
| `linalg_covariance`, `linalg_pca` | relocate (SIGMA overlap) |

LDLT, eigen, `pinv`, rcond remain later. No `*_d` / complex factorizations
existed in mathbits (R08); they do now.

## Tensor — rewrite (later)

`tensor_f`, `tensor_view`, `tensor_numel`, `tensor_offset`, `tensor_get`/`set`,
`tensor_sum_axis`. No strides, overflow-unchecked `numel`. Not in P0 umbrella.

## Geometry — rewrite (P4)

P4 in `geom.h`: `nw_vec3_*`, `nw_quat_*`, `nw_rigid_*`, `nw_aabb_*`,
`nw_sphere_*`, `nw_so3_exp/log_*`, `nw_se3_exp/log_*`, right perturbation.
`f32`/`f64`. xyzw matches Lagrange `lg_quat_t` by field, not by
pointer-cast promise (D011). Integrators that lived in mathbits
`geometry.h` move to P6. P9F SIMD (D019) in `detail/geom_isa_gen.h`.

## Differentiation — rewrite (P5)

P5 in `ad.h`: `nw_dual_*`, `nw_hdual_*`, `nw_dual3_*`,
`nw_jacobian_*`, `nw_gradient_*`, `nw_directional_*`, `nw_hessian_*`,
`nw_fd_jacobian_*`, `nw_cstep_deriv_f64`. `f32`/`f64`. Dual/hyper-dual
algebra plus caller-workspace Jacobian and Hessian. Lagrange autodiff
CR3BP / STM RK4 / Taylor are not copied (P6 + Lagrange). Reverse mode
later. Domain policy is D012.

## Integrators — rewrite (P6)

P6 in `ode.h`: `nw_ode_euler/rk2/rk4/rk4_n_*`, `nw_ode_kick/drift/verlet_*`,
`nw_ode_symplectic_euler_*`, `nw_ode_velocity_verlet_*`,
`nw_ode_stm_eye/stm_rk4_*`. `f32`/`f64`. Caller workspace, no dim cap
(R07). Kepler/splitting, DOP853, CR3BP, and Taylor stay in Lagrange.

`mathbits_integrate_euler`, `_verlet`, `_rk4` (hidden malloc R07),
`vec3f_integrate_verlet` are rewritten as the above.

## Matrix functions / Krylov — rewrite (P7)

No `expm` / GMRES / Lanczos / `funm` existed at the baseline tag.
P7 adds `funm.h` (`nw_expm_*`, four precisions) and `krylov.h`
(`nw_cg_*`, `nw_gmres_*`, `nw_expmv_*`, dense `*_mat_*` wrappers;
`f32`/`f64`). Caller workspace, no dim cap (R07). `logm` / `sqrtm` /
Schur-Parlett stay later.

## Optimization — rewrite (P8)

P8 in `optim.h`: `nw_optim_gd_*`, `nw_optim_lbfgs_*`, `nw_optim_lm_*`,
plus `nw_*_work_*` queries. `f32`/`f64`. Caller workspace, no dim cap
(R07). mathbits `optim_gd` / `optim_lbfgs` hid malloc and returned 1
on the iteration cap; `optim_lm` was a stub. D015.

## NN — retain-experimental / relocate

`nn_dense`, `nn_sequential`, `nn_forward*`, GELU, workspace alloc. Owner TBD.
Not in 0.1.

## Graph / sparse / samplers — relocate or retain-experimental

`mat/sparse.h`, `adjacency.h`, `transition.h`, `samplers/gibbs.h`,
`samplers/metropolis.h`. Not dense numerical core.

## Physical storage — relocate

`storage.h` (`mb_storage_desc`, `mb_buffer_ref`), `storage_ggml.h`. Metadata,
not kernels. GGML job dropped from CI.

## Provenance

All of the above is original to this repository at the pinned tag. Lagrange
math/transform/SIMD/AD/ODE extraction is P4/P5/P6/P10. P4 geometry and
P5 dual/hyper-dual/Jacobian/Hessian and P6 generic ODE / STM RK4 and
P7 expm / CG / GMRES / expmv and P8 GD / L-BFGS / LM and P9 ISA / optional
CBLAS dispatch and P9D CUDA (`cuda.h`, `numberwang::cuda`) are in tree.
CR3BP and Taylor jets stay in Lagrange. Do not import code with
uncertain licensing.
