/*
 * numberwang - status.h
 * Common status family. No assert as runtime error handling.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 */

#ifndef NUMBERWANG_STATUS_H
#define NUMBERWANG_STATUS_H

#include "config.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    NW_OK = 0,
    NW_INVALID_ARGUMENT,
    NW_INVALID_SHAPE,
    NW_OVERFLOW,
    NW_INSUFFICIENT_WORKSPACE,
    NW_UNSUPPORTED,
    NW_SINGULAR,
    NW_NOT_POSITIVE_DEFINITE,
    NW_RANK_DEFICIENT,
    NW_NONFINITE,
    NW_NO_CONVERGENCE,
    NW_NUMERICAL_BREAKDOWN,
    NW_INFEASIBLE,
    NW_CALLBACK_FAILED,
    NW_BACKEND_FAILED
} nw_status;

#define NW_THATS_NUMBERWANG NW_OK

NW_INLINE const char *nw_status_string(nw_status s) {
    switch (s) {
        case NW_OK: return "NW_OK";
        case NW_INVALID_ARGUMENT: return "NW_INVALID_ARGUMENT";
        case NW_INVALID_SHAPE: return "NW_INVALID_SHAPE";
        case NW_OVERFLOW: return "NW_OVERFLOW";
        case NW_INSUFFICIENT_WORKSPACE: return "NW_INSUFFICIENT_WORKSPACE";
        case NW_UNSUPPORTED: return "NW_UNSUPPORTED";
        case NW_SINGULAR: return "NW_SINGULAR";
        case NW_NOT_POSITIVE_DEFINITE: return "NW_NOT_POSITIVE_DEFINITE";
        case NW_RANK_DEFICIENT: return "NW_RANK_DEFICIENT";
        case NW_NONFINITE: return "NW_NONFINITE";
        case NW_NO_CONVERGENCE: return "NW_NO_CONVERGENCE";
        case NW_NUMERICAL_BREAKDOWN: return "NW_NUMERICAL_BREAKDOWN";
        case NW_INFEASIBLE: return "NW_INFEASIBLE";
        case NW_CALLBACK_FAILED: return "NW_CALLBACK_FAILED";
        case NW_BACKEND_FAILED: return "NW_BACKEND_FAILED";
        default: return "NW_STATUS_UNKNOWN";
    }
}

NW_INLINE int nw_status_is_ok(nw_status s) {
    return s == NW_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_STATUS_H */
