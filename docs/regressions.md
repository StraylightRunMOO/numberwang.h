# Regression catalog

Fixtures are pinned against tag `mathbits-0.1.0-experimental`. Tests live in
`tests/test_regressions.c` (CTest `WILL_FAIL` until the owning phase flips
them) plus dedicated unit tests as APIs land.

| ID | Contract | mathbits evidence | Owner | Status |
|---|---|---|---|---|
| R01 | In-place Cholesky reads all of `A` before writing `L`. Aliasing `L==A` must not zero the input first. | `linalg_cholesky` zeros `L` then reads `A` | P3a | done (`nw_chol_factor_*`) |
| R02 | Transpose is a stride swap, valid for gemm/gemv. | `mat_transpose_view` keeps `ld` | P1 (view) / P2 (gemm) | done |
| R03 | Column view uses the matrix row stride and the requested column. | `mat_col_copy_view` ignores `c` | P1 | done (`nw_mat_*_col`) |
| R04 | Diagonal view stride is `rs+cs`. | `mat_diagonal` is unit-stride prefix | P1 | done (`nw_mat_*_diag`) |
| R05 | QR stores compact Householder reflectors. No classical Gram-Schmidt fallback. | `linalg_qr` overwrites Householder with CGS | P3b | done (`nw_qr_factor_*`) |
| R06 | Shape mismatch is `NW_INVALID_SHAPE`. No silent `min` truncation. | `mat_gemm` / `mat_gemv` / `mat_add_inplace` | P2 | done |
| R07 | Factorizations and multi-step algorithms allocate only via caller workspace. | `linalg_solve`, lstsq, syev, svd, RK4, residual_norm, optim | P3 / P6 / P7 / P8 | done (`nw_*_work_*`, `nw_ode_rk4_*`, `nw_expm_*`, `nw_cg_*`, `nw_optim_*`) |
| R08 | f64 (and later c32/c64) factorizations exist with the same contract as f32. | no `linalg_*_d` | P3a | done (`f32`/`f64`/`c32`/`c64`) |
| R09 | CBLAS uses official headers and explicit dispatch. No hand-written prototype. | `cblas_sgemm` declaration, unused | P9A | done (`<cblas.h>` via `NUMBERWANG_CBLAS`, `nw_*_try_cblas_*`) |
| R10 | `beta==0` is write-only. NaN in the output buffer is overwritten, not propagated. | `mat_gemv` reads `y` | P2 | done |
| R11 | Distinct statuses for invalid shape, singular, not SPD, nonfinite, insufficient workspace. | `int` 0/1 | P0 (enum) / P3 (use) | done |
| R12 | No process-global allocator mutation on the hot path. | `mathbits_set_alloc` | P0 | done |
| R13 | SVD is not a default `AᵀA` eigensolve. | `linalg_svd` | P3b | done (one-sided Jacobi) |
| R14 | Least squares is QR (or SVD), not normal equations. | `linalg_lstsq` | P3b | done (`nw_lstsq_*` pivoted QR) |
