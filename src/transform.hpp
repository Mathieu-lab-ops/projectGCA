#pragma once

#include <cmath>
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

enum class Motion { none, arm, torso_turn, body_shake, gesture };

struct Transform {
    bool flip;
    int degrees;
    int exposure_percent = 0;
    Motion motion = Motion::none;
    int motion_percent = 0;
    std::uint32_t first_image = 0;
    int grain_percent = 0;
};

constexpr int max_exposure_percent = 50;
constexpr int default_motion_percent = 100;
constexpr int max_motion_percent = 200;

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

// SplitMix64 gives each pixel a local stream, independent of thread scheduling.
CXR_PIXEL_FUNCTION double uniform_open(std::uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    auto bits = state;
    bits = (bits ^ (bits >> 30)) * 0xbf58476d1ce4e5b9ULL;
    bits = (bits ^ (bits >> 27)) * 0x94d049bb133111ebULL;
    bits ^= bits >> 31;
    return (static_cast<double>(bits >> 12) + 0.5) * (1.0 / 4503599627370496.0);
}

CXR_PIXEL_FUNCTION double poisson_count(double mean, std::uint64_t& state) {
    if (mean < 10.0) {
        const double threshold = exp(-mean);
        double product = uniform_open(state);
        int count = 0;
        while (product > threshold) {
            product *= uniform_open(state);
            ++count;
        }
        return count;
    }

    // Hoermann's PTRS rejection sampler avoids a loop proportional to brightness.
    const double b = 0.931 + 2.53 * sqrt(mean);
    const double a = -0.059 + 0.02483 * b;
    const double quick_accept = 0.9277 - 3.6224 / (b - 2.0);
    const double inverse_alpha = 1.1239 + 1.1328 / (b - 3.4);
    for (;;) {
        const double u = uniform_open(state) - 0.5;
        const double v = uniform_open(state);
        const double distance = 0.5 - fabs(u);
        const double count = floor((2.0 * a / distance + b) * u + mean + 0.43);
        if (distance >= 0.07 && v <= quick_accept) {
            return count;
        }
        if (count < 0 || (distance < 0.013 && v > distance)) {
            continue;
        }
        const double proposal = v * inverse_alpha / (a / (distance * distance) + b);
        if (log(proposal) <= -mean + count * log(mean) - lgamma(count + 1.0)) {
            return count;
        }
    }
}

CXR_PIXEL_FUNCTION Pixel grain_pixel(Pixel value, int percent, std::uint32_t image,
                                     std::size_t pixel) {
    std::uint64_t state = (static_cast<std::uint64_t>(image) << 32) + pixel;
    // Use synthetic counts for display intensities and independent Gaussian read noise.
    constexpr double levels_per_count = 65535.0 / 2048.0;
    const double mean = value / levels_per_count;
    const double shot = (poisson_count(mean, state) - mean) * levels_per_count;
    const double radius = sqrt(-2.0 * log(uniform_open(state)));
    const double read = 384.0 * radius * cos(6.283185307179586 * uniform_open(state));
    const double noisy = value + (shot + read) * (percent / 50.0);
    if (noisy <= 0) return 0;
    if (noisy >= 65535) return 65535;
    return static_cast<Pixel>(noisy + 0.5);
}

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

CXR_PIXEL_FUNCTION float interpolated_pixel(const Pixel* input, Shape shape,
                                            float source_x, float source_y) {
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
    return upper_value + fy * (lower_value - upper_value);
}

CXR_PIXEL_FUNCTION Pixel rotated_pixel(const Pixel* input, Shape shape,
                                       Rotation rotation, int x, int y) {
    const float dx = x - rotation.center_x;
    const float dy = y - rotation.center_y;
    // Sample the input with the inverse of the output rotation.
    const float source_x = rotation.cosine * dx - rotation.sine * dy + rotation.center_x;
    const float source_y = rotation.sine * dx + rotation.cosine * dy + rotation.center_y;
    return static_cast<Pixel>(interpolated_pixel(input, shape, source_x, source_y) + 0.5f);
}

struct MotionField {
    float center_x;
    float center_y;
    float inverse_radius_x;
    float inverse_radius_y;
    float displacement_x;
    float displacement_y;
    float turn;
    float pivot_x;
    float pivot_y;
};

CXR_PIXEL_FUNCTION MotionField make_motion_field(Shape shape, Transform transform,
                                                std::uint32_t image) {
    // Mix the image index and motion type so batch size and backend cannot change the path.
    std::uint32_t seed = (transform.first_image + image) * 0x9e3779b9u +
                         static_cast<std::uint32_t>(transform.motion) * 0x85ebca6bu;
    seed ^= seed >> 16;
    seed *= 0x7feb352du;
    seed ^= seed >> 15;
    const float side = (seed & 1u) ? 1.0f : -1.0f;
    const float direction = (seed & 2u) ? 1.0f : -1.0f;
    const float tilt = static_cast<float>((seed >> 2) & 255u) / 255.0f - 0.5f;
    const float variation = 0.8f + 0.4f * static_cast<float>((seed >> 10) & 255u) / 255.0f;
    const float scale = variation * (transform.motion_percent / 100.0f);
    const float width = static_cast<float>(shape.width);
    const float height = static_cast<float>(shape.height);
    const float distance = (width < height ? width : height) * scale;
    switch (transform.motion) {
        case Motion::arm:
            // Swing around the shoulder, with a small shoulder translation.
            return {(0.5f + side * 0.40f) * width, 0.30f * height,
                    1 / (0.22f * width), 1 / (0.33f * height),
                    0, side * direction * 0.002f * distance,
                    direction * (0.022f + 0.008f * tilt) * scale,
                    (0.5f + side * 0.32f) * width, 0.16f * height};
        case Motion::torso_turn:
            return {0.5f * width, 0.33f * height, 1 / (0.66f * width), 1 / (0.49f * height),
                    0, 0, direction * 0.023f * scale, 0.5f * width, 0.63f * height};
        case Motion::body_shake:
            // Zero inverse radii give the entire frame the same translation.
            return {0, 0, 0, 0,
                    direction * 0.005f * distance, (0.001f + 0.004f * tilt) * distance,
                    0, 0, 0};
        case Motion::gesture:
            return {(0.5f + side * 0.42f) * width, 0.29f * height,
                    1 / (0.14f * width), 1 / (0.18f * height),
                    direction * (0.002f + 0.002f * tilt) * distance,
                    side * 0.003f * distance, 0, 0, 0};
        case Motion::none:
            return {};
    }
    return {};
}

CXR_PIXEL_FUNCTION float clamp_coordinate(float value, int size) {
    const float last = static_cast<float>(size - 1);
    return value < 0 ? 0.0f : (value > last ? last : value);
}

CXR_PIXEL_FUNCTION Pixel motion_pixel(const Pixel* input, Shape shape,
                                      MotionField field, int x, int y) {
    const float rx = (x - field.center_x) * field.inverse_radius_x;
    const float ry = (y - field.center_y) * field.inverse_radius_y;
    const float interior = 1 - (rx * rx + ry * ry);
    if (interior <= 0) {
        return input[static_cast<std::size_t>(y) * shape.width + x];
    }
    // Taper the displacement at the edge of the moving region.
    const float weight = interior * interior * (3 - 2 * interior);
    const float dx = weight * (field.displacement_x - field.turn * (y - field.pivot_y));
    const float dy = weight * (field.displacement_y + field.turn * (x - field.pivot_x));
    const float abs_x = dx < 0 ? -dx : dx;
    const float abs_y = dy < 0 ? -dy : dy;
    const float length = abs_x > abs_y ? abs_x : abs_y;
    const int taps = 2 + static_cast<int>(length);
    const float step = 1.0f / taps;
    float sum = 0;
    for (int tap = 0; tap < taps; ++tap) {
        // Symmetric midpoints keep the original pose at the center of the exposure.
        const float time = (tap - 0.5f * (taps - 1)) * step;
        const float source_x = clamp_coordinate(x - time * dx, shape.width);
        const float source_y = clamp_coordinate(y - time * dy, shape.height);
        sum += interpolated_pixel(input, shape, source_x, source_y);
    }
    return static_cast<Pixel>(sum / taps + 0.5f);
}

#undef CXR_PIXEL_FUNCTION

}  // namespace cxr
