# Straylight numeric storage ABI — revision 1

The normative definitions live in
[`include/numberwang/number_abi.h`](../include/numberwang/number_abi.h). It is the
dependency-free C99/C11 header for numerical storage types shared across the
Straylight C libraries. C++ clients may include it as well. Numberwang's umbrella
header includes it; other single-header libraries may embed an identical copy
with its guard, version check, and MIT license intact. ABI v1 uses the `sl_*`
prefix and `STRAYLIGHT_NUMBER_ABI_*` macros.

## Scalar and aggregate storage

All types are naturally aligned, native-endian, and have no ownership,
allocator, reference count, dynamic dispatch, or VM state. Compile-time
checks reject unsupported byte/float widths or aggregate layouts.

| C type | Storage bytes | Meaning |
|---|---:|---|
| `sl_bool8` | 1 | 0 or 1 |
| `sl_i8`, `sl_u8` | 1 | signed/unsigned integer |
| `sl_i16`, `sl_u16` | 2 | signed/unsigned integer |
| `sl_i32`, `sl_u32` | 4 | signed/unsigned integer |
| `sl_i64`, `sl_u64` | 8 | signed/unsigned integer |
| `sl_i128`, `sl_u128` | 16 | 64-bit limbs `lo`, `hi`; signed representation is two's complement |
| `sl_f16_bits`, `sl_bf16_bits` | 2 | raw binary16/bfloat16 encodings, not arithmetic types |
| `sl_f32`, `sl_f64` | 4, 8 | IEEE binary32/binary64 |
| `sl_complex32`, `sl_complex64` | 8, 16 | real then imaginary, component width in name |
| `sl_ratio64` | 24 | reduced unsigned magnitude numerator/denominator, byte sign, 7 reserved zero bytes |
| `sl_q64` | 8 | signed fixed-point raw integer, external fractional bit count 0–63 |
| `sl_q16_16`, `sl_uq16_16` | 4 | signed/unsigned fixed point with 16 fractional bits |

Revision 1 uses fixed-width `sl_dtype` (uint32_t) identifiers, not a C enum
object across ABI boundaries. `sl_dtype_size()` provides element size.
IDs are explicit and must never be reassigned. Unknown IDs yield size zero.
These IDs are independent of GGML/Safetensors/NumPy/VM-specific type tags:
translate with a switch, never cast the ID. For example, Safetensors C64
means two binary32 components (SL_DTYPE_COMPLEX_F32), not sl_complex64.

## Complex values vs views

Define storage with the shared struct, e.g. `sl_complex64 z = {3.0, 2.0};`.
Radix aliases its public complex types to these types, so a pointer or
value can cross the two APIs directly. A split-complex FFT interface
continues to use two scalar arrays; it should not be changed merely to
adopt the shared value type. If an interleaved adapter is needed, copy
`re` and `im` into caller-owned scratch arrays or consume interleaved
data through a kernel that genuinely supports the layout.

Same size is not type compatibility: arrays of structs are not scalar
arrays in the C abstract machine. Do not cast `sl_complex64 *` to
`double *`, an unrelated complex struct pointer, or a native complex
pointer and dereference it. Copy fields or use memcpy under a verified
layout contract. For C99 complex, construct/decompose explicitly and
preserve signed zero when that matters. Natural alignment is the target
compiler's ABI alignment; this is not a promise that every architecture
uses eight-byte alignment for double.

## Wide integers and fixed point

The `lo`/ `hi` limb fields have fixed significance independent of host
byte order. This permits portable unsigned extraction and avoids exposing
`__int128` calling conventions or relying on compiler extensions. Existing
EigenMOO native-int128 implementation can map its values to/from these
limbs. The ABI does **not** define arbitrary precision storage, overflow,
rounding or promotion rules; perform those in the numerical implementation
or language runtime.

Q64 carries only raw storage, not a fractional bit count. Scale belongs
to the surrounding column, tensor or API descriptor. Do not reinterpret
Q data as ordinary integers numerically or mix differently scaled samples.

## Compatibility and versioning

- The header is the single source of truth. Pin a commit when vendoring;
  compare the complete embedded definition against the canonical file.
- A new or incompatible storage definition must bump the revision; included
  copies with different revisions fail at compile time.
- Native object layouts are not a wire or file format. Serialize explicit
  little-/big-endian scalar encodings and metadata, never raw struct bytes.
- The ABI is a storage contract, not a promise of identical function
  calling conventions across unrelated compilers, platforms, or GPU APIs.
  Prefer pointer+count APIs for arrays, and compile consumer and producer
  for a compatible target. No packing pragmas or stronger per-object
  alignment requirements.
- A tensor view ABI (strides, devices, ownership/lifetime, quantized blocks)
  and a VM tagged value (`NaN-box`) representation are separate layers.
  Do not bake them into these scalar types.
- Ratio producers set reserved bytes to zero, sign to 0 or 1; denominator
  is positive; a zero numerator has denominator 1. An input denominator
  of zero is invalid, not a representation of zero.

## Migration

- **Radix:** canonical ABI types for complex codec and reduced ratio output.
- **Numberwang:** include the contract; `nw_c32` / `nw_c64` alias the shared
  complex storage types.
- **Reckon:** add typed registers and opcodes, retaining the current f64
  register ABI until the typed version is ready.
- **Hogshead:** use field-wise conversion from its current scale/offset
  factor structs; avoid replacing their layout in place.
- **Tensio:** map explicit dtype IDs to its independent container dtypes;
  pass typed/validated storage, not unaligned mapped-byte pointers.
- **Notorious-FFT / FastAndFourier:** maintain existing split/interleaved
  APIs, add opt-in adapters where they eliminate staging work.
- **Dyplex:** Q16.16 unsigned raw output corresponds to sl_uq16_16.
- **Pigeon / EigenMOO:** map language/VM representations at foreign-function
  boundaries, not within the VM's NaN-boxed values.

Individual consumers should adopt the contract after their own ABI, parity
and serialization tests. This document does not claim those migrations
have already been performed.
