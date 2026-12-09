#include "png_io.hpp"

#ifdef CXR_ENABLE_CUDA
#include "cuda_backend.hpp"
#include <optional>
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cctype>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

namespace fs = std::filesystem;
using cxr::Pixel;
using cxr::Shape;
using cxr::Transform;
using Clock = std::chrono::steady_clock;

constexpr const char* usage =
    "Usage: cxr_augment INPUT_DIR OUTPUT_DIR [--cpu | --benchmark] "
    "[--batch N] [--limit N] [--runs N] [--angle DEG ...] [--exposure PERCENT]\n"
    "  --exposure PERCENT  Brighten and darken the original and each rotation "
    "(0-50, default 20, 0 disables).\n";

struct Options {
    fs::path input;
    fs::path output;
    bool cpu = false;
    bool benchmark = false;
    int batch_size = 4;
    int limit = 0;
    int runs = 10;
    int exposure_percent = 20;
    std::vector<int> angles;
};

int parse_int(std::string_view value, std::string_view name, int min, int max) {
    if (!value.empty() && value.front() == '+') {
        value.remove_prefix(1);
        if (value.empty() || value.front() < '0' || value.front() > '9') {
            throw std::invalid_argument("Invalid value for " + std::string(name));
        }
    }
    int result = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        result < min || result > max) {
        throw std::invalid_argument("Invalid value for " + std::string(name) +
                                    " (expected " + std::to_string(min) + ".." +
                                    std::to_string(max) + ")");
    }
    return result;
}

Options parse_options(int argc, char** argv) {
    if (argc < 3) {
        throw std::invalid_argument("Provide an input and output directory. See --help.");
    }
    Options options;
    options.input = fs::u8path(argv[1]);
    options.output = fs::u8path(argv[2]);
    bool has_runs = false;
    for (int i = 3; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--cpu") {
            options.cpu = true;
        } else if (flag == "--benchmark") {
            options.benchmark = true;
        } else if (flag == "--batch" || flag == "--limit" || flag == "--runs" ||
                   flag == "--angle" || flag == "--exposure") {
            if (++i == argc) {
                throw std::invalid_argument("Missing value for " + std::string(flag));
            }
            if (flag == "--batch") {
                options.batch_size = parse_int(argv[i], flag, 1, 65535);
            } else if (flag == "--limit") {
                options.limit = parse_int(argv[i], flag, 1, std::numeric_limits<int>::max());
            } else if (flag == "--runs") {
                options.runs = parse_int(argv[i], flag, 1, 1000);
                has_runs = true;
            } else if (flag == "--exposure") {
                options.exposure_percent = parse_int(argv[i], flag, 0, cxr::max_exposure_percent);
            } else {
                const int angle = parse_int(argv[i], flag, -180, 180);
                if (std::find(options.angles.begin(), options.angles.end(), angle) == options.angles.end()) {
                    options.angles.push_back(angle);
                }
            }
        } else {
            throw std::invalid_argument("Unknown option: " + std::string(flag));
        }
    }
    if ((options.cpu && options.benchmark) || (has_runs && !options.benchmark)) {
        throw std::invalid_argument("--benchmark requires CUDA, and --runs requires --benchmark");
    }
    if (options.angles.empty()) {
        options.angles = {-5, 5};
    }
    return options;
}

std::vector<fs::path> find_images(const Options& options) {
    std::vector<fs::path> paths;
    for (const auto& entry : fs::directory_iterator(options.input)) {
        std::string extension = entry.path().extension().string();
        std::transform(extension.begin(), extension.end(), extension.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        if (extension == ".png" && entry.is_regular_file()) {
            paths.push_back(entry.path());
        }
    }
    std::sort(paths.begin(), paths.end());
    if (paths.empty()) {
        throw std::runtime_error("No PNG images in " + options.input.string());
    }
    if (options.limit && paths.size() > static_cast<std::size_t>(options.limit)) {
        paths.resize(options.limit);
    }
    return paths;
}

struct Batch {
    Shape shape{};
    std::vector<Pixel> pixels;
    std::vector<fs::path> filenames;
};

struct Result {
    Transform transform;
    std::string name;
    double cpu_ms = 0;
    double kernel_ms = 0;
    double gpu_ms = 0;
    int max_difference = 0;

    std::string suffix() const {
        return "_" + name + ".png";
    }
};

#ifdef CXR_ENABLE_CUDA
void benchmark(cxr::CudaBackend& cuda, const Batch& batch, Pixel* output,
               Pixel* reference, Result& result, int runs) {
    const int count = static_cast<int>(batch.filenames.size());
    const auto* input = batch.pixels.data();
    cuda.upload(input, batch.shape, count);
    cuda.apply(output, result.transform, false);
    cxr::run_cpu(input, reference, batch.shape, count, result.transform);

    double cpu_ms = 0;
    double kernel_ms = 0;
    double gpu_ms = 0;
    for (int run = 0; run < runs; ++run) {
        const auto cpu_start = Clock::now();
        cxr::run_cpu(input, reference, batch.shape, count, result.transform);
        cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - cpu_start).count();
        const auto gpu_start = Clock::now();
        cuda.upload(input, batch.shape, count);
        kernel_ms += cuda.apply(output, result.transform, true);
        gpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - gpu_start).count();
    }

    int difference = 0;
    for (std::size_t pixel = 0; pixel < batch.pixels.size(); ++pixel) {
        const int delta = static_cast<int>(output[pixel]) - reference[pixel];
        difference = std::max(difference, delta < 0 ? -delta : delta);
    }
    int tolerance = 0;
    if (!result.transform.flip && result.transform.degrees != 0) {
        // The exposure curve can expand a one-level interpolation difference to two.
        tolerance = result.transform.exposure_percent == 0 ? 1 : 2;
    }
    if (difference > tolerance) {
        throw std::runtime_error("CPU and CUDA output differ for " + result.suffix() +
                                 " by " + std::to_string(difference) + " intensity levels");
    }
    result.cpu_ms += cpu_ms / runs;
    result.kernel_ms += kernel_ms / runs;
    result.gpu_ms += gpu_ms / runs;
    result.max_difference = std::max(result.max_difference, difference);
}
#endif

class Augmenter {
public:
    explicit Augmenter(const Options& options) : options_(options) {
        results_.push_back({{true, 0}, "flip"});
        for (const int angle : options.angles) {
            results_.push_back({{false, angle}, "rot_" + std::to_string(angle)});
        }
        if (options.exposure_percent != 0) {
            add_exposures(0, "");
            for (const int angle : options.angles) {
                add_exposures(angle, "rot_" + std::to_string(angle) + "_");
            }
        }
        if (!options.cpu) {
#ifdef CXR_ENABLE_CUDA
            cuda_.emplace();
#else
            throw std::runtime_error("Built without CUDA. Pass --cpu or build with CXR_ENABLE_CUDA=ON.");
#endif
        }
    }

    void process(const Batch& batch) {
        const int count = static_cast<int>(batch.filenames.size());
        output_.resize(batch.pixels.size());
        if (options_.benchmark) {
            reference_.resize(batch.pixels.size());
        }
#ifdef CXR_ENABLE_CUDA
        if (cuda_ && !options_.benchmark) {
            cuda_->upload(batch.pixels.data(), batch.shape, count);
        }
#endif
        for (auto& result : results_) {
            if (options_.cpu) {
                cxr::run_cpu(batch.pixels.data(), output_.data(), batch.shape, count, result.transform);
            }
#ifdef CXR_ENABLE_CUDA
            else if (options_.benchmark) {
                benchmark(*cuda_, batch, output_.data(), reference_.data(), result, options_.runs);
            } else {
                cuda_->apply(output_.data(), result.transform, false);
            }
#endif
            for (int i = 0; i < count; ++i) {
                auto name = batch.filenames[i];
                name += result.suffix();
                cxr::write_png(options_.output / name, batch.shape,
                               output_.data() + static_cast<std::size_t>(i) * batch.shape.pixels());
            }
        }
        ++batches_;
        images_ += batch.filenames.size();
    }

    void report() const {
        std::cout << images_ << " input images, " << batches_ << " batches, "
                  << images_ * results_.size() << " output PNG files\n";
        if (!options_.benchmark) {
            return;
        }
        std::cout << "Sum of batch means (" << options_.runs << " runs per batch)\n"
                  << "transform,cpu_ms,kernel_ms,gpu_with_copies_ms,speedup,max_pixel_difference\n"
                  << std::fixed << std::setprecision(3);
        for (const auto& result : results_) {
            std::cout << result.name << ',' << result.cpu_ms << ',' << result.kernel_ms << ',' << result.gpu_ms
                      << ',' << result.cpu_ms / result.gpu_ms << ',' << result.max_difference << '\n';
        }
    }

private:
    void add_exposures(int degrees, const std::string& prefix) {
        results_.push_back({{false, degrees, options_.exposure_percent}, prefix + "overexposed"});
        results_.push_back({{false, degrees, -options_.exposure_percent}, prefix + "underexposed"});
    }

    const Options& options_;
    std::vector<Result> results_;
    std::vector<Pixel> output_;
    std::vector<Pixel> reference_;
    std::size_t batches_ = 0;
    std::size_t images_ = 0;
#ifdef CXR_ENABLE_CUDA
    std::optional<cxr::CudaBackend> cuda_;
#endif
};

void augment(const Options& options) {
    const auto paths = find_images(options);
    if (fs::exists(options.output) && fs::equivalent(options.input, options.output)) {
        throw std::invalid_argument("Use a separate output directory.");
    }
    Augmenter augmenter(options);
    fs::create_directories(options.output);
    Batch batch;
    for (const auto& path : paths) {
        auto image = cxr::read_png(path);
        if (!batch.filenames.empty() &&
            (!(image.shape == batch.shape) ||
             batch.filenames.size() == static_cast<std::size_t>(options.batch_size))) {
            augmenter.process(batch);
            batch.pixels.clear();
            batch.filenames.clear();
        }
        batch.shape = image.shape;
        batch.pixels.insert(batch.pixels.end(), image.pixels.begin(), image.pixels.end());
        batch.filenames.push_back(path.stem());
    }
    augmenter.process(batch);
    augmenter.report();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    try {
        augment(parse_options(argc, argv));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
