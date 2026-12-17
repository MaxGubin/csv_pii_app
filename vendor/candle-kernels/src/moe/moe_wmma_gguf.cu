// Pascal (sm_61) stub: WMMA tensor-core MoE kernels need sm_70+. Aborts if called.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
extern "C" void moe_gemm_gguf_prefill(const void*, const uint8_t*, const int32_t*, const int32_t*,
    const float*, float*, int, int, int, int, int, int, int, cudaStream_t) {
  fprintf(stderr, "moe_gemm_gguf_prefill is not available on this GPU (needs sm_70+)\n");
  abort();
}
