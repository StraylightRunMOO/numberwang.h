# Numberwang contracts (P0/P1)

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
- Frozen storage ABI v1 keeps `mb_*` and `MATHBITS_NUMBER_ABI_*`

There is no mathbits compatibility ABI. `include/mathbits/mathbits.h` is a
compile-time error.

## Precision

`f32` / `f64` / `c32` / `c64`. `c32` is two binary32 components, `c64` two
binary64. Public ABI uses `nw_c32` / `nw_c64` (`mb_complex32` / `mb_complex64`).
Do not assume C complex or `std::complex` layout. Binary32/binary64 properties
are required only for features that need them (`number_abi.h` already checks).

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
P0 ships scalar capability bits only. No silent fallback.

## Thread safety

Views and workspaces are not internally synchronized. One mutable workspace
belongs to one caller/thread unless the caller synchronizes externally.
Immutable data may be shared.

## Header-only model

`#define NW_IMPLEMENTATION` in exactly one TU. P0 has no out-of-line symbols.
Later large kernels may move to a compiled TU.
