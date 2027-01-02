/* Runtime BLAS thread clamping to prevent OpenBLAS/BLIS/MKL oversubscription
 * inside OpenMP parallel regions (e.g. when SLURM sets OPENBLAS_NUM_THREADS > 1). */
#if defined(__linux__) || defined(__APPLE__)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <string.h>
#endif

void librsbint_clamp_blas_threads_c(int nthreads) {
#if defined(__linux__) || defined(__APPLE__)
    typedef void (*set_int_fn)(int);
    static const char *const kSymbols[3] = {
        "openblas_set_num_threads",
        "bli_thread_set_num_threads",
        "mkl_set_num_threads_local",
    };
    for (int i = 0; i < 3; ++i) {
        void *sym = dlsym(RTLD_DEFAULT, kSymbols[i]);
        if (sym != NULL) {
            set_int_fn fn = NULL;
            memcpy(&fn, &sym, sizeof(fn));
            fn(nthreads);
        }
    }
#else
    (void)nthreads;
#endif
}
