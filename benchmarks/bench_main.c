#define _POSIX_C_SOURCE 200809L
#define NW_IMPLEMENTATION
#include "numberwang/numberwang.h"
#include <stdio.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void) {
    unsigned char storage[1 << 16];
    nw_workspace ws;
    void *p;
    int i;
    double t0, t1;
    const int reps = 100000;

    if (nw_workspace_init(&ws, storage, sizeof(storage), 32) != NW_OK) {
        return 1;
    }
    t0 = now_s();
    for (i = 0; i < reps; ++i) {
        nw_workspace_reset(&ws);
        (void)nw_workspace_alloc(&ws, 64, 32, &p);
        (void)nw_workspace_alloc(&ws, 128, 16, &p);
    }
    t1 = now_s();
    printf("wangbench workspace bump  %d  %.3f ms\n", reps, (t1 - t0) * 1e3);

    {
        float A[64];
        float B[64];
        float C[64];
        nw_mat_f32 a, b, c;
        const int gemm_reps = 20000;
        int k;
        for (k = 0; k < 64; ++k) {
            A[k] = (float)k;
            B[k] = (float)(64 - k);
            C[k] = 0.0f;
        }
        (void)nw_mat_f32_from_rowmajor(&a, A, 8, 8);
        (void)nw_mat_f32_from_rowmajor(&b, B, 8, 8);
        (void)nw_mat_f32_from_rowmajor(&c, C, 8, 8);
        t0 = now_s();
        for (k = 0; k < gemm_reps; ++k) {
            (void)nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                              nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                              0.0f, c);
        }
        t1 = now_s();
        printf("wangbench gemm 8x8 f32     %d  %.3f ms\n", gemm_reps, (t1 - t0) * 1e3);
    }
    return 0;
}
