#include "kittens.cuh"
#include <math_constants.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <limits>
#include <torch/extension.h>

using namespace kittens;

using GlobalMatrix = gl2<float, -1, -1>;

// Padding contributes negative infinity to the maximum and zero after exp.
template<int Tile>
__device__ void load_vector(rv_fl<Tile> &values, const GlobalMatrix &input, int row, int tile) {
    if (input.cols() - tile * Tile >= Tile) {
        warp::load(values, input, {row, tile});
        return;
    }
    #pragma unroll
    for (int j = 0; j < rv_fl<Tile>::outer_dim; ++j) {
        const int col = tile * Tile + j * WARP_THREADS + laneid();
        values[j][0] = col < input.cols() ? input.raw_ptr[size_t(row) * input.cols() + col] : -CUDART_INF_F;
    }
}

template<int Tile>
__device__ void store_vector(GlobalMatrix &out, const rv_fl<Tile> &values, int row, int tile) {
    if (out.cols() - tile * Tile >= Tile) {
        warp::store(out, values, {row, tile});
        return;
    }
    #pragma unroll
    for (int j = 0; j < rv_fl<Tile>::outer_dim; ++j) {
        const int col = tile * Tile + j * WARP_THREADS + laneid();
        if (col < out.cols()) out.raw_ptr[size_t(row) * out.cols() + col] = values[j][0];
    }
}

template<int Tile>
__global__ __launch_bounds__(128) void softmax_wide_kernel(GlobalMatrix x, GlobalMatrix out) {
    const int row = blockIdx.x;
    rv_fl<Tile> values;
    load_vector<Tile>(values, x, row, warpid());
    float maximum, total;
    warp::max(maximum, values);
    __shared__ float partial[4];
    if (laneid() == 0) partial[warpid()] = maximum;
    __syncthreads();
    maximum = -CUDART_INF_F;
    for (int w = 0; w < 4; ++w) maximum = fmaxf(maximum, partial[w]);
    __syncthreads();
    warp::sub(values, values, maximum);
    warp::exp(values, values);
    warp::sum(total, values);
    if (laneid() == 0) partial[warpid()] = total;
    __syncthreads();
    total = 0.f;
    for (int w = 0; w < 4; ++w) total += partial[w];
    warp::div(values, values, total);
    store_vector<Tile>(out, values, row, warpid());
}

// One warp per row. Maintain a running max and rescale the denominator as it changes.
__global__ void softmax_online_kernel(GlobalMatrix x, GlobalMatrix out) {
    const int row = blockIdx.x * 4 + warpid();
    if (row >= x.rows()) return;
    rv_fl<256> values;
    float maximum = -CUDART_INF_F, total = 0.f;
    const int tiles = (x.cols() + 255) / 256;
    for (int tile = 0; tile < tiles; ++tile) {
        load_vector<256>(values, x, row, tile);
        float chunk_max, chunk_sum;
        warp::max(chunk_max, values);
        float next_max = fmaxf(maximum, chunk_max);
        // An all-masked chunk has zero mass until a finite value is seen.
        if (next_max == -CUDART_INF_F) {
            // Preserve NaNs even when max reduction ignores them alongside -inf.
            warp::sum(chunk_sum, values);
            if (isnan(chunk_sum)) total = chunk_sum;
            continue;
        }
        warp::sub(values, values, next_max);
        warp::exp(values, values);
        warp::sum(chunk_sum, values);
        total = total * expf(maximum - next_max) + chunk_sum;
        maximum = next_max;
    }
    for (int tile = 0; tile < tiles; ++tile) {
        load_vector<256>(values, x, row, tile);
        warp::sub(values, values, maximum);
        warp::exp(values, values);
        warp::div(values, values, total);
        store_vector<256>(out, values, row, tile);
    }
}

torch::Tensor softmax(torch::Tensor x, bool online) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32, "expected CUDA float32 input");
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "expected a contiguous matrix");
    TORCH_CHECK(x.numel() <= std::numeric_limits<int>::max() &&
                x.size(0) < std::numeric_limits<int>::max() - 4 &&
                x.size(1) < std::numeric_limits<int>::max() - 4096, "matrix is too large");
    const c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::empty_like(x);
    if (!x.numel()) return out;
    const size_t rows = x.size(0), cols = x.size(1);
    GlobalMatrix input{x.data_ptr<float>(), nullptr, nullptr, rows, cols};
    GlobalMatrix output{out.data_ptr<float>(), nullptr, nullptr, rows, cols};
    auto stream = c10::cuda::getCurrentCUDAStream();
    if (online || cols > 16384)
        softmax_online_kernel<<<(rows + 3) / 4, 128, 0, stream>>>(input, output);
    else if (cols <= 1024)
        softmax_wide_kernel<256><<<rows, 128, 0, stream>>>(input, output);
    else if (cols <= 4096)
        softmax_wide_kernel<1024><<<rows, 128, 0, stream>>>(input, output);
    else
        softmax_wide_kernel<4096><<<rows, 128, 0, stream>>>(input, output);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("softmax", &softmax, pybind11::arg("x"), pybind11::arg("online") = false);
}
