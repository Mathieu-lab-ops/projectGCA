#pragma once

#include "transform.hpp"

#include <filesystem>
#include <vector>

namespace cxr {

struct Image {
    Shape shape;
    std::vector<Pixel> pixels;
};

Image read_png(const std::filesystem::path& path);
void write_png(const std::filesystem::path& path, Shape shape, const Pixel* pixels);

}  // namespace cxr
