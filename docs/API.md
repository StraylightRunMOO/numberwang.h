# API

Numberwang public API by module.

See [contracts.md](contracts.md) and the headers under `include/numberwang/`.
Complex elementary functions live in `scalar.h` (`nw_c64_exp`, `nw_c32_sqrt`,
`nw_c64_arg`, ...; D023). FP16/BF16 storage codecs live there too
(`nw_f16_from_f32`, `nw_f32_from_f16`, `nw_bf16_from_f32`,
`nw_f32_from_bf16`; D029). Strided convert lives in `convert.h`
(`nw_convert_f16_to_f32`, `nw_convert_mat_bf16_to_f32`, ...).
`nw_f16` / `nw_bf16` are `uint16_t` encodings with views in `view.h`.
INT8 / block INT4 live in `quant.h` (`nw_dot_i8_f32`, `nw_dot_i4_f32`,
`nw_convert_i8_to_f32`, `nw_cvec_i4`; D030). Fused dequant GEMV/GEMM
lives there too (`nw_gemv_f16_f32`, `nw_gemm_i8_f32`, `nw_gemv_i4_f32`,
...; D031). D032 hardens integer rounding, metadata, sizing, and
overlap checks. D033 adds SIMD for contiguous quantized dot products and
explicit signed-INT8 activation APIs `nw_dot_i8_i8` (exact int64 code dot)
and `nw_gemv_i8_i8_f32` (caller-provided scales, f32 output);
see [contracts.md](contracts.md) for error behavior.
P2 BLAS lives in `include/numberwang/blas.h` (`nw_gemm_f32`, `nw_trsm_c64`, ...).
P3 factorizations live in `include/numberwang/linalg.h` (`nw_chol_factor_f32`,
`nw_lu_solve_c64`, `nw_qr_factor_f64`, `nw_lstsq_f32`, `nw_svd_c32`, ...).
P4 geometry lives in `include/numberwang/geom.h` (`nw_quat_f32_rotate`,
`nw_so3_exp_f64`, `nw_rigid_f32_mul`, ...).
P5 differentiation lives in `include/numberwang/ad.h` (`nw_dual_f32_sq`,
`nw_jacobian_f64`, `nw_hessian_f32`, `nw_cstep_deriv_f64`, ...).
P6 integration lives in `include/numberwang/ode.h` (`nw_ode_rk4_f32`,
`nw_ode_velocity_verlet_f64`, `nw_ode_stm_rk4_f32`, ...).
P7 matrix functions live in `include/numberwang/funm.h` (`nw_expm_f32`,
`nw_expm_c64`, ...) and Krylov in `include/numberwang/krylov.h`
(`nw_cg_f64`, `nw_gmres_mat_f32`, `nw_expmv_f64`, ...).
P8 optimization lives in `include/numberwang/optim.h` (`nw_optim_gd_f32`,
`nw_optim_lbfgs_f64`, `nw_optim_lm_f32`, ...).
P9 dispatch lives in `backend.h` / `blas.h` (`nw_backend_active_info`,
`NW_CAP_ISA`, `NW_CAP_CBLAS`, `NUMBERWANG_CBLAS`).
P9D CUDA lives in `include/numberwang/cuda.h` (`nw_cuda_gemm_f32`,
`nw_cuda_chol_factor_f64`, ...), linked as `numberwang::cuda`.
P9E LAPACK dispatch lives in `linalg.h` (`NUMBERWANG_LAPACK`,
`NW_CAP_LAPACK`, `NW_LAPACK_BACKEND`).
P9F SIMD geometry lives in `geom.h` / `detail/geom_isa_gen.h`
(NEON / AVX2 vec3 and quat; D019).
P9G packing scratch lives in `blas.h` (`nw_pack_mat_f32`,
`nw_gemm_packed_f64`, `nw_pack_vec_c32`, ...; D020). Persistent
pack and packed GEMV live there too (`nw_pack_mat_into_f32` returns
`nw_cmat_*`; `nw_cmat_borrow_packed_f32`, `nw_pack_cmat_copy_f32`,
`nw_gemv_packed_f64`, ...; D027/D028).
P9H AVX-512 BLAS lives in `detail/blas_isa_gen.h` (`__AVX512F__`,
16-wide f32 / 8-wide f64, AVX2 remainder; D021).

Installed CMake package: `find_package(numberwang)` loads
`numberwang-config.cmake` and `numberwang::numberwang`. The catalog
`numberwang_regressions` asserts R01–R14.
Host baselines: `wangbench` / `wangbench_scalar` / `wangbench_isa` /
`wangbench_cblas`, recorded in [baselines.md](baselines.md) (D024–D028).
`wangbench` verifies full outputs against an independent scalar
reference before timing and exits nonzero on mismatch (D026).
`nw_last_dispatch()` reports the kernel that accepted the last BLAS or
LAPACK call. AUTO CBLAS cutoffs are per operation (`NW_CBLAS_AXPY_MIN`,
`NW_CBLAS_GEMV_MIN`, `NW_CBLAS_GEMM_MIN`, `NW_CBLAS_GEMM_SKINNY`).
