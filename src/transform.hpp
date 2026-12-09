#pragma once

#include <cstddef>
#include <cstdint>

namespace cxr {

using Pixel = std::uint16_t;

struct Shape {
    int width;
    int height;

    std::size_t pixels() const {
        return static_cast<std::size_t>(width) * height;
    }

    bool operator==(Shape other) const {
        return width == other.width && height == other.height;
    }
};

struct Transform {
    bool flip;
    int degrees;
    int exposure_percent = 0;
};

constexpr int max_exposure_percent = 50;

struct Rotation {
    float cosine;
    float sine;
    float center_x;
    float center_y;
};

Rotation make_rotation(Shape shape, int degrees);
void run_cpu(const Pixel* input, Pixel* output, Shape shape, int count,
             Transform transform);

#ifdef __CUDACC__
#define CXR_PIXEL_FUNCTION __host__ __device__ inline
#else
#define CXR_PIXEL_FUNCTION inline
#endif

CXR_PIXEL_FUNCTION Pixel exposed_pixel(Pixel value, int percent) {
    if (percent == 0) {
        return value;
    }

    // Taper the change to zero at black and white to avoid clipping.
    constexpr std::uint64_t white = 65535;
    constexpr auto denominator = white * 100;
    const int strength = percent < 0 ? -percent : percent;
    const auto numerator = value * (white - value) * strength;
    const int change = static_cast<int>((numerator + denominator / 2) / denominator);
    return static_cast<Pixel>(percent < 0 ? value - change : value + change);
}

CXR_PIXEL_FUNCTION Pixel rotated_pixel(const Pixel* input, Shape shape,
                                       Rotation rotation, int x, int y) {
    const float dx = x - rotation.center_x;
    const float dy = y - rotation.center_y;
    // Sample the input with the inverse of the output rotation.
    const float source_x = rotation.cosine * dx - rotation.sine * dy + rotation.center_x;
    const float source_y = rotation.sine * dx + rotation.cosine * dy + rotation.center_y;
    if (source_x < 0 || source_y < 0 ||
        source_x > shape.width - 1 || source_y > shape.height - 1) {
        return 0;
    }

    const int left = static_cast<int>(source_x);
    const int top = static_cast<int>(source_y);
    const int right = left + (left < shape.width - 1);
    const int bottom = top + (top < shape.height - 1);
    const float fx = source_x - left;
    const float fy = source_y - top;
    const Pixel* upper = input + static_cast<std::size_t>(top) * shape.width;
    const Pixel* lower = input + static_cast<std::size_t>(bottom) * shape.width;
    const float upper_value = upper[left] + fx * (upper[right] - upper[left]);
    const float lower_value = lower[left] + fx * (lower[right] - lower[left]);
    return static_cast<Pixel>(upper_value + fy * (lower_value - upper_value) + 0.5f);
}

#undef CXR_PIXEL_FUNCTION

}  // namespace cxr
