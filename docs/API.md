# API

The mathbits API document is historical. Numberwang has no compatibility shim.

See [contracts.md](contracts.md) and the headers under `include/numberwang/`.
P2 BLAS lives in `include/numberwang/blas.h` (`nw_gemm_f32`, `nw_trsm_c64`, ...).
P3 factorizations live in `include/numberwang/linalg.h` (`nw_chol_factor_f32`,
`nw_lu_solve_c64`, `nw_qr_factor_f64`, `nw_lstsq_f32`, `nw_svd_c32`, ...).
