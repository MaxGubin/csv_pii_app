// Pascal (sm_61) stub: WMMA tensor-core MoE kernels need sm_70+. Aborts if called.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
extern "C" void moe_gemm_wmma(const void*, const void*, const int32_t*, const int32_t*, const float*,
    void*, int32_t*, int32_t*, int, int, int, int, int, int, bool, cudaStream_t) {
  fprintf(stderr, "moe_gemm_wmma is not available on this GPU (needs sm_70+)\n");
  abort();
}
