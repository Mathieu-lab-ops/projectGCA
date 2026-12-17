#include "cuda_backend.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace cxr {
namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::string message = std::string(operation) + ": " + cudaGetErrorString(status);
        if (status == cudaErrorMemoryAllocation) {
            message += ". Try a smaller --batch.";
        }
        throw std::runtime_error(message);
    }
}

__global__ void flip_images(const Pixel* input, Pixel* output, Shape shape) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= shape.width || y >= shape.height) {
        return;
    }
    const auto row = (static_cast<std::size_t>(blockIdx.z) * shape.height + y) * shape.width;
    output[row + x] = input[row + shape.width - 1 - x];
}

__global__ void rotate_images(const Pixel* input, Pixel* output, Shape shape, Rotation rotation,
                              int exposure_percent) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= shape.width || y >= shape.height) {
        return;
    }
    const auto offset = static_cast<std::size_t>(blockIdx.z) * shape.height * shape.width;
    const auto pixel = static_cast<std::size_t>(y) * shape.width + x;
    const auto value = rotated_pixel(input + offset, shape, rotation, x, y);
    output[offset + pixel] = exposed_pixel(value, exposure_percent);
}

__global__ void expose_images(const Pixel* input, Pixel* output, Shape shape, int exposure_percent) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= shape.width || y >= shape.height) {
        return;
    }
    const auto pixel = (static_cast<std::size_t>(blockIdx.z) * shape.height + y) * shape.width + x;
    output[pixel] = exposed_pixel(input[pixel], exposure_percent);
}

__global__ void grain_images(const Pixel* input, Pixel* output, Shape shape, Transform transform) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= shape.width || y >= shape.height) {
        return;
    }
    const auto pixel = static_cast<std::size_t>(y) * shape.width + x;
    const auto index = static_cast<std::size_t>(blockIdx.z) * shape.height * shape.width + pixel;
    output[index] = grain_pixel(input[index], transform.grain_percent,
                                transform.first_image + blockIdx.z, pixel);
}

__global__ void blur_images(const Pixel* input, Pixel* output, Shape shape, Transform transform) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= shape.width || y >= shape.height) {
        return;
    }
    const auto offset = static_cast<std::size_t>(blockIdx.z) * shape.height * shape.width;
    const auto pixel = static_cast<std::size_t>(y) * shape.width + x;
    const auto motion = make_motion_field(shape, transform, blockIdx.z);
    output[offset + pixel] = motion_pixel(input + offset, shape, motion, x, y);
}

}  // namespace

CudaBackend::CudaBackend() {
    check(cudaEventCreate(&start_), "Create start event");
    const auto result = cudaEventCreate(&stop_);
    if (result != cudaSuccess) {
        cudaEventDestroy(start_);
        check(result, "Create stop event");
    }
}

CudaBackend::~CudaBackend() {
    cudaFree(input_);
    cudaFree(output_);
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
}

void CudaBackend::reserve(std::size_t bytes) {
    if (bytes <= capacity_) {
        return;
    }
    check(cudaFree(input_), "Free input buffer");
    input_ = nullptr;
    check(cudaFree(output_), "Free output buffer");
    output_ = nullptr;
    capacity_ = 0;
    check(cudaMalloc(reinterpret_cast<void**>(&input_), bytes), "Allocate input buffer");
    check(cudaMalloc(reinterpret_cast<void**>(&output_), bytes), "Allocate output buffer");
    capacity_ = bytes;
}

void CudaBackend::upload(const Pixel* input, Shape shape, int count) {
    const auto bytes = shape.pixels() * count * sizeof(Pixel);
    reserve(bytes);
    check(cudaMemcpy(input_, input, bytes, cudaMemcpyHostToDevice), "Copy input to GPU");
    shape_ = shape;
    count_ = count;
}

void CudaBackend::reuse_output_as_input() {
    std::swap(input_, output_);
}

double CudaBackend::apply(Pixel* output, Transform transform, bool measure) {
    const auto bytes = shape_.pixels() * count_ * sizeof(Pixel);
    const dim3 threads(32, 8);
    const dim3 blocks((shape_.width + threads.x - 1) / threads.x,
                      (shape_.height + threads.y - 1) / threads.y, count_);
    const auto rotation = make_rotation(shape_, transform.degrees);

    if (measure) {
        check(cudaEventRecord(start_), "Record start event");
    }
    if (transform.flip) {
        flip_images<<<blocks, threads>>>(input_, output_, shape_);
    } else if (transform.grain_percent != 0) {
        grain_images<<<blocks, threads>>>(input_, output_, shape_, transform);
    } else if (transform.motion != Motion::none) {
        blur_images<<<blocks, threads>>>(input_, output_, shape_, transform);
    } else if (transform.degrees == 0 && transform.exposure_percent != 0) {
        expose_images<<<blocks, threads>>>(input_, output_, shape_, transform.exposure_percent);
    } else {
        rotate_images<<<blocks, threads>>>(input_, output_, shape_, rotation, transform.exposure_percent);
    }
    check(cudaGetLastError(), "Launch transform kernel");
    if (measure) {
        check(cudaEventRecord(stop_), "Record stop event");
    }
    check(cudaMemcpy(output, output_, bytes, cudaMemcpyDeviceToHost), "Copy output to CPU");
    if (!measure) {
        return 0;
    }

    float kernel_ms = 0;
    check(cudaEventElapsedTime(&kernel_ms, start_, stop_), "Measure kernel");
    return kernel_ms;
}

}  // namespace cxr
