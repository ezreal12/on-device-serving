/*
 * Minimal OpenMP 4.5 header shim for the Android NDK r27 toolchain.
 *
 * Why this exists: the NDK ships the prebuilt runtime
 *   toolchains/llvm/prebuilt/<host>/lib/clang/18/lib/linux/aarch64/libomp.so
 * but it does NOT ship omp.h in the sysroot. ggml includes <omp.h> and calls a
 * small subset of the API, so declaring exactly that subset lets clang's
 * -fopenmp lower `#pragma omp` constructs against the NDK runtime without
 * touching the vendored llama.cpp tree.
 *
 * The declarations below match the C ABI exported by libomp.so (verified with
 * llvm-nm -D: omp_get_num_threads@@VERSION, omp_get_thread_num@@VERSION, ...).
 * Add a declaration here only after confirming the symbol exists in the .so.
 */
#ifndef ONDEVICE_LIBOMP_OMP_H
#define ONDEVICE_LIBOMP_OMP_H

#ifdef __cplusplus
extern "C" {
#endif

int  omp_get_num_threads(void);
int  omp_get_thread_num(void);
int  omp_get_max_threads(void);
void omp_set_num_threads(int num_threads);
int  omp_get_num_procs(void);
int  omp_in_parallel(void);
int  omp_get_thread_limit(void);
void omp_set_dynamic(int dynamic_threads);
int  omp_get_dynamic(void);
double omp_get_wtime(void);
double omp_get_wtick(void);

#ifdef __cplusplus
}
#endif

#endif /* ONDEVICE_LIBOMP_OMP_H */
