#include "transform.hpp"

#include <algorithm>
#include <cmath>

namespace cxr {

Rotation make_rotation(Shape shape, int degrees) {
    const float center_x = (shape.width - 1) * 0.5f;
    const float center_y = (shape.height - 1) * 0.5f;
    // Keep quarter turns exact at the image boundary.
    switch (degrees) {
        case 0: return {1, 0, center_x, center_y};
        case 90: return {0, 1, center_x, center_y};
        case -90: return {0, -1, center_x, center_y};
        case 180:
        case -180: return {-1, 0, center_x, center_y};
    }
    constexpr double radians_per_degree = 3.14159265358979323846 / 180.0;
    const double radians = degrees * radians_per_degree;
    return {static_cast<float>(std::cos(radians)), static_cast<float>(std::sin(radians)),
            center_x, center_y};
}

void run_cpu(const Pixel* input, Pixel* output, Shape shape, int count,
             Transform transform) {
    if (transform.degrees == 0 && transform.exposure_percent != 0) {
        std::transform(input, input + shape.pixels() * count, output, [transform](Pixel value) {
            return exposed_pixel(value, transform.exposure_percent);
        });
        return;
    }

    const auto rotation = make_rotation(shape, transform.degrees);
    for (int image = 0; image < count; ++image) {
        const auto offset = static_cast<std::size_t>(image) * shape.pixels();
        const Pixel* source = input + offset;
        Pixel* destination = output + offset;
        if (transform.grain_percent != 0) {
            for (std::size_t pixel = 0; pixel < shape.pixels(); ++pixel) {
                destination[pixel] = grain_pixel(source[pixel], transform.grain_percent,
                                                 transform.first_image + image, pixel);
            }
            continue;
        }
        const auto motion = make_motion_field(shape, transform, image);
        for (int y = 0; y < shape.height; ++y) {
            const auto row = static_cast<std::size_t>(y) * shape.width;
            if (transform.flip) {
                std::reverse_copy(source + row, source + row + shape.width, destination + row);
            } else if (transform.motion != Motion::none) {
                for (int x = 0; x < shape.width; ++x) {
                    destination[row + x] = motion_pixel(source, shape, motion, x, y);
                }
            } else {
                for (int x = 0; x < shape.width; ++x) {
                    const auto value = rotated_pixel(source, shape, rotation, x, y);
                    destination[row + x] = exposed_pixel(value, transform.exposure_percent);
                }
            }
        }
    }
}

}  // namespace cxr
