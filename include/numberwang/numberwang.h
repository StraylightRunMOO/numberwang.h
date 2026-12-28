/*
 * numberwang - header-only C11 numerical substrate
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * In exactly one translation unit:
 *   #define NW_IMPLEMENTATION
 *   #include "numberwang/numberwang.h"
 *
 * Consumers may include individual headers (view.h, workspace.h, ...) instead.
 *
 * Version: 0.1.0
 * License: MIT
 */

#ifndef NUMBERWANG_H
#define NUMBERWANG_H

#include "number_abi.h"
#include "config.h"
#include "status.h"
#include "core.h"
#include "scalar.h"
#include "view.h"
#include "convert.h"
#include "quant.h"
#include "workspace.h"
#include "backend.h"
#include "op.h"
#include "blas.h"
#include "linalg.h"
#include "geom.h"
#include "ad.h"
#include "ode.h"
#include "funm.h"
#include "krylov.h"
#include "optim.h"

#if defined(NW_IMPLEMENTATION) && !defined(NW_IMPLEMENTED)
#define NW_IMPLEMENTED
/* Out-of-line kernels are reserved for later phases. P0–P9A–C is header-only.
 * P9D CUDA is an optional compiled adapter (include/numberwang/cuda.h).
 * P9E LAPACK is opt-in via NUMBERWANG_LAPACK (official lapacke.h). */
#endif

#endif /* NUMBERWANG_H */
