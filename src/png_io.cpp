#include "png_io.hpp"

#include <png.h>

#include <cstdio>
#include <memory>
#include <stdexcept>

namespace cxr {
namespace {

class PngStream {
public:
    PngStream(const std::filesystem::path& path, bool writing)
        : file_(open_file(path, writing), &std::fclose), writing_(writing) {
        if (!file_) {
            throw std::runtime_error("Cannot open " + path.string());
        }
        png = writing ? png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr)
                      : png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
        if (png) {
            info = png_create_info_struct(png);
        }
        if (!info) {
            destroy();
            throw std::runtime_error("Cannot initialize libpng");
        }
    }

    ~PngStream() { destroy(); }
    std::FILE* file() const { return file_.get(); }

    png_structp png = nullptr;
    png_infop info = nullptr;

    PngStream(const PngStream&) = delete;
    PngStream& operator=(const PngStream&) = delete;

private:
    static std::FILE* open_file(const std::filesystem::path& path, bool writing) {
#ifdef _WIN32
        return _wfopen(path.c_str(), writing ? L"wb" : L"rb");
#else
        return std::fopen(path.c_str(), writing ? "wb" : "rb");
#endif
    }

    void destroy() {
        if (writing_) {
            png_destroy_write_struct(&png, &info);
        } else {
            png_destroy_read_struct(&png, &info, nullptr);
        }
    }

    std::unique_ptr<std::FILE, decltype(&std::fclose)> file_;
    bool writing_;
};

void decode(PngStream& stream, const std::filesystem::path& path) {
    // Keep objects with destructors outside libpng's setjmp/longjmp region.
    if (setjmp(png_jmpbuf(stream.png))) {
        throw std::runtime_error("Cannot decode " + path.string());
    }
    png_set_user_limits(stream.png, 16384, 16384);
    png_init_io(stream.png, stream.file());
    png_read_png(stream.png, stream.info, PNG_TRANSFORM_EXPAND_16, nullptr);
}

Pixel read_sample(const png_byte* bytes, int depth) {
    if (depth == 8) {
        return static_cast<Pixel>(bytes[0] * 257u);
    }
    return static_cast<Pixel>((bytes[0] << 8) | bytes[1]);
}

void encode(PngStream& stream, const std::filesystem::path& path, Shape shape,
            const Pixel* pixels, png_byte* row) {
    if (setjmp(png_jmpbuf(stream.png))) {
        throw std::runtime_error("Cannot encode " + path.string());
    }
    png_init_io(stream.png, stream.file());
    png_set_IHDR(stream.png, stream.info, shape.width, shape.height, 16,
                 PNG_COLOR_TYPE_GRAY, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT,
                 PNG_FILTER_TYPE_DEFAULT);
    png_write_info(stream.png, stream.info);
    for (int y = 0; y < shape.height; ++y) {
        for (int x = 0; x < shape.width; ++x) {
            const Pixel pixel = pixels[static_cast<std::size_t>(y) * shape.width + x];
            row[2 * x] = static_cast<png_byte>(pixel >> 8);
            row[2 * x + 1] = static_cast<png_byte>(pixel & 0xff);
        }
        png_write_row(stream.png, row);
    }
    png_write_end(stream.png, stream.info);
    if (std::fflush(stream.file()) != 0) {
        throw std::runtime_error("Cannot finish writing " + path.string());
    }
}

}  // namespace

Image read_png(const std::filesystem::path& path) {
    PngStream stream(path, false);
    decode(stream, path);
    const Shape shape{static_cast<int>(png_get_image_width(stream.png, stream.info)),
                      static_cast<int>(png_get_image_height(stream.png, stream.info))};
    const int depth = png_get_bit_depth(stream.png, stream.info);
    const int channels = png_get_channels(stream.png, stream.info);
    if ((depth != 8 && depth != 16) || channels < 1 || channels > 4) {
        throw std::runtime_error("Unsupported PNG format in " + path.string());
    }

    Image image{shape, std::vector<Pixel>(shape.pixels())};
    const auto rows = png_get_rows(stream.png, stream.info);
    const int bytes_per_sample = depth / 8;
    const int bytes_per_pixel = channels * bytes_per_sample;
    for (int y = 0; y < shape.height; ++y) {
        Pixel* destination = image.pixels.data() + static_cast<std::size_t>(y) * shape.width;
        for (int x = 0; x < shape.width; ++x) {
            const png_byte* pixel = rows[y] + x * bytes_per_pixel;
            const Pixel first = read_sample(pixel, depth);
            if (channels <= 2) {
                destination[x] = first;
            } else {
                const Pixel green = read_sample(pixel + bytes_per_sample, depth);
                const Pixel blue = read_sample(pixel + 2 * bytes_per_sample, depth);
                destination[x] = static_cast<Pixel>(
                    (299u * first + 587u * green + 114u * blue + 500u) / 1000u);
            }
        }
    }
    return image;
}

void write_png(const std::filesystem::path& path, Shape shape, const Pixel* pixels) {
    std::vector<png_byte> row(static_cast<std::size_t>(shape.width) * 2);
    PngStream stream(path, true);
    encode(stream, path, shape, pixels, row.data());
}

}  // namespace cxr
