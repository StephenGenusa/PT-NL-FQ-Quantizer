// Viterbi search over the NariQ bitshift trellis (16-bit state, k-bit steps, codebook in nariq/encode/codec.py).
// One block per 256-weight tile. Costs live in global memory (L2-resident at the batch sizes used).
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float cb_value(uint32_t s) {
    const uint32_t x = s * 0x83DCD12Du;
    return (float) ((int) (((x >> 2) & 63) + ((x >> 10) & 63) + ((x >> 18) & 63) + ((x >> 26) & 63)) - 126);
}

// targets [T, 256] in grid units (ring order); constraint [T]: -1 or v, which forces s_0 >> k == v and
// s_255 & low == v (a tail-biting path). states [T, 256] int32, err [T].
// launched with 1024 threads: caps registers at 64 per thread (sm_80 otherwise allocates 66 and the launch fails)
__global__ void __launch_bounds__(1024, 1) viterbi_kernel(const float * __restrict__ targets, const int * __restrict__ constraint, int k,
                               float * __restrict__ cost, float * __restrict__ mbuf, uint8_t * __restrict__ back,
                               int * __restrict__ states, float * __restrict__ err) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int low_bits = 16 - k;
    const int nm = 1 << low_bits;
    const uint32_t low = (uint32_t) nm - 1;
    const float * tg = targets + (size_t) t * 256;
    float * C = cost + (size_t) t * 65536;
    float * M = mbuf + (size_t) t * nm;
    uint8_t * B = back + (size_t) t * 256 * nm;
    const int v = constraint[t];

    const float w0 = tg[0];
    for (int s = tid; s < 65536; s += nt) {
        const float d = w0 - cb_value(s);
        C[s] = (v < 0 || (s >> k) == v) ? d * d : INFINITY;
    }
    __syncthreads();
    for (int p = 1; p < 256; ++p) {
        for (int m = tid; m < nm; m += nt) {
            float best = C[m];
            int bh = 0;
            for (int h = 1; h < (1 << k); ++h) {
                const float c = C[(h << low_bits) | m];
                if (c < best) {
                    best = c;
                    bh = h;
                }
            }
            M[m] = best;
            B[(size_t) p * nm + m] = (uint8_t) bh;
        }
        __syncthreads();
        const float w = tg[p];
        for (int s = tid; s < 65536; s += nt) {
            const float d = w - cb_value(s);
            C[s] = M[s >> k] + d * d;
        }
        __syncthreads();
    }

    __shared__ float red_c[1024];
    __shared__ int red_s[1024];
    float bc = INFINITY;
    int bs = 0;
    for (int s = tid; s < 65536; s += nt) {
        if (v >= 0 && (int) ((uint32_t) s & low) != v) {
            continue;
        }
        if (C[s] < bc) {
            bc = C[s];
            bs = s;
        }
    }
    red_c[tid] = bc;
    red_s[tid] = bs;
    __syncthreads();
    for (int off = nt / 2; off > 0; off >>= 1) {
        if (tid < off && (red_c[tid + off] < red_c[tid] || (red_c[tid + off] == red_c[tid] && red_s[tid + off] < red_s[tid]))) {
            red_c[tid] = red_c[tid + off];
            red_s[tid] = red_s[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        int s = red_s[0];
        int * out = states + (size_t) t * 256;
        out[255] = s;
        for (int p = 255; p > 0; --p) {
            const int m = s >> k;
            const int h = B[(size_t) p * nm + m];
            s = (h << low_bits) | m;
            out[p - 1] = s;
        }
        err[t] = red_c[0];
    }
}

void viterbi(torch::Tensor targets, torch::Tensor constraint, int64_t k, torch::Tensor cost, torch::Tensor mbuf,
             torch::Tensor back, torch::Tensor states, torch::Tensor err) {
    TORCH_CHECK(targets.is_cuda() && targets.dtype() == torch::kFloat && targets.is_contiguous() && targets.size(1) == 256);
    TORCH_CHECK(k >= 1 && k <= 6);
    const int T = (int) targets.size(0);
    TORCH_CHECK(cost.numel() >= (int64_t) T * 65536 && mbuf.numel() >= ((int64_t) T << (16 - k)) &&
                back.numel() >= ((int64_t) T * 256 << (16 - k)));
    TORCH_CHECK(constraint.dtype() == torch::kInt && states.dtype() == torch::kInt && err.dtype() == torch::kFloat);
    if (T == 0) {
        return;
    }
    auto stream = c10::cuda::getCurrentCUDAStream();
    viterbi_kernel<<<T, 1024, 0, stream>>>(targets.data_ptr<float>(), constraint.data_ptr<int>(), (int) k,
                                           cost.data_ptr<float>(), mbuf.data_ptr<float>(), back.data_ptr<uint8_t>(),
                                           states.data_ptr<int>(), err.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// codes [K/16, N/16, 8 k] int32 (tile (i, J) = input block i, output block J) -> out [N, K] bf16 = grid * s16[i]
__global__ void decode_kernel(const uint32_t * __restrict__ words, const __half * __restrict__ s16, int k, int64_t K,
                              int64_t N, __nv_bfloat16 * __restrict__ out) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t kt = K / 16, nt = N / 16;
    if (gid >= kt * nt * 256) {
        return;
    }
    const int p = (int) (gid & 255);
    const int64_t tile = gid >> 8;
    const int64_t i = tile / nt, J = tile % nt;
    const int nw = 8 * k, total = 256 * k;
    const uint32_t * t = words + tile * nw;
    const int start = ((p + 1) * k - 16 + total) % total;
    const int w = start >> 5, o = start & 31;
    const uint64_t pair = ((uint64_t) t[w] << 32) | t[(w + 1) % nw];
    const uint32_t state = (uint32_t) (pair >> (48 - o)) & 0xFFFFu;
    const float v = cb_value(state) * __half2float(s16[i]);
    const int a = p >> 3, jj = p & 7;
    const int row = (a >> 2) + 8 * ((jj >> 2) & 1);
    const int col = 2 * (a & 3) + (jj & 1) + 8 * ((jj >> 1) & 1);
    out[(16 * J + row) * K + 16 * i + col] = __float2bfloat16(v);
}

torch::Tensor decode(torch::Tensor words, torch::Tensor s16, int64_t k) {
    TORCH_CHECK(words.is_cuda() && words.dtype() == torch::kInt && words.dim() == 3 && words.is_contiguous());
    TORCH_CHECK(s16.dtype() == torch::kHalf && s16.is_contiguous() && words.size(2) == 8 * k);
    const int64_t K = 16 * words.size(0), N = 16 * words.size(1);
    auto out = torch::empty({N, K}, words.options().dtype(torch::kBFloat16));
    const int64_t n = K * N;
    auto stream = c10::cuda::getCurrentCUDAStream();
    decode_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(
        (const uint32_t *) words.data_ptr<int>(), (const __half *) s16.data_ptr<at::Half>(), (int) k, K, N,
        (__nv_bfloat16 *) out.data_ptr<at::BFloat16>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("viterbi", &viterbi, "NariQ trellis Viterbi");
    m.def("decode", &decode, "NariQ codes -> grid * s16 [N, K] bf16");
}
