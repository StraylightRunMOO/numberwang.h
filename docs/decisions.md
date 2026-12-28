# Decision log

## D001 — Rename in place, no legacy ABI

Numberwang replaces mathbits in this git history. Breaking changes are
authorized. Old public symbols are not shims. `include/mathbits/mathbits.h`
`#error`s. Baseline tag: `mathbits-0.1.0-experimental`.

## D002 — Repository identity is numberwang.h

GitHub identity and header comments use
https://github.com/StraylightRunMOO/numberwang.h
matching sibling header-only repos (`suspenders.h`, `telnetty.h`, `swizz.h`).
The CMake project and include directory remain `numberwang`.
The GitHub remote is `StraylightRunMOO/numberwang.h`.

## D003 — Keep `mb_*` storage ABI v1

`number_abi.h` stays revision 1 with `mb_*` types and
`MATHBITS_NUMBER_ABI_*` guards so embedders that copied it remain compatible.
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
tolerances. Bitwise equality with mathbits is not a goal, including where
mathbits was wrong.

## D010 — P2 overlap checks

Vector–vector aliasing uses exact logical overlap (`nw_strided_overlap`).
Matrix vs matrix/vector uses a bounding storage span (`nw_rect_span_overlap`),
which is conservative for padded disjoint blocks. Exact in-place exceptions
are listed per operation in `docs/contracts.md`. Negative strides remain
`NW_UNSUPPORTED`.
