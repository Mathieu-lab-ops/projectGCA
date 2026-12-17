#pragma once

#include "transform.hpp"

#include <cuda_runtime_api.h>

namespace cxr {

class CudaBackend {
public:
    CudaBackend();
    ~CudaBackend();
    CudaBackend(const CudaBackend&) = delete;
    CudaBackend& operator=(const CudaBackend&) = delete;

    void upload(const Pixel* input, Shape shape, int count);
    void reuse_output_as_input();
    double apply(Pixel* output, Transform transform, bool measure);

private:
    void reserve(std::size_t bytes);

    Pixel* input_ = nullptr;
    Pixel* output_ = nullptr;
    std::size_t capacity_ = 0;
    Shape shape_{};
    int count_ = 0;
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
};

}  // namespace cxr
