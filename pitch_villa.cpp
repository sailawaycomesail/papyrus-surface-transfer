// Local CPU bridge to the unmodified vc_reader library. Binary stdout is a JSON
// header line, optional vertex and validity arrays, then each requested XYZ map.
#include <vc_reader/tifxyz.hpp>

#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

using Json = nlohmann::json;
using Raster = vcr::grid::Raster;

template <class T> T number(std::string_view arg) {
    T value{};
    const auto end = arg.data() + arg.size();
    auto result = std::from_chars(arg.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(value))
        throw std::invalid_argument("expected a finite numeric argument");
    return value;
}

template <class T> void emit(const std::vector<T>& data) {
    std::cout.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
}

int main(int argc, char** argv) {
    try {
        if (argc < 2 || !std::filesystem::is_directory(argv[1]))
            throw std::invalid_argument(
                "usage: pitch-villa LOCAL_GRID [--read] [--full row col h w | --uv row col dv du h w]...");
        const auto path = std::filesystem::canonical(argv[1]);
        auto surface = vcr::tifxyz::read(path.string());
        const auto shape = surface.fullShape();
        bool read = argc == 2;
        std::vector<Raster> windows;
        for (int i = 2; i < argc;) {
            std::string_view mode = argv[i++];
            if (mode == "--read") {
                read = true;
                continue;
            }
            const bool full = mode == "--full";
            const int count = full ? 4 : 6;
            if ((!full && mode != "--uv") || argc - i < count)
                throw std::invalid_argument("invalid raster arguments");
            const int h = number<int>(argv[i + count - 2]), w = number<int>(argv[i + count - 1]);
            if (h <= 0 || w <= 0 || std::int64_t(h) * w > 16777216)
                throw std::invalid_argument("raster must contain 1 to 16777216 pixels");
            if (full) {
                const auto r = number<std::int64_t>(argv[i]), c = number<std::int64_t>(argv[i+1]);
                if (r < 0 || c < 0 || r > shape[0] - h || c > shape[1] - w)
                    throw std::invalid_argument("window outside the full-resolution canvas");
                windows.push_back(surface.fullRaster({r, c}, {h, w}));
            } else {
                const auto r = number<double>(argv[i]), c = number<double>(argv[i+1]);
                const auto dv = number<double>(argv[i+2]), du = number<double>(argv[i+3]);
                if (!(dv > 0 && du > 0)) throw std::invalid_argument("steps must be positive");
                windows.push_back({c, r, du, dv, w, h});
            }
            i += count;
        }
        Json header = {{"shape_rc", {surface.rows(), surface.cols()}},
                       {"full_shape_rc", shape}, {"scale_rc", surface.metadata().scale},
                       {"uuid", surface.metadata().uuid}, {"read", read}, {"windows", Json::array()}};
        for (const auto& grid : windows) {
            header["windows"].push_back({{"origin_rc", {grid.y0, grid.x0}}, {"step_rc", {grid.sy, grid.sx}},
                                         {"shape_rc", {grid.height, grid.width}}});
        }
        if (read) {
            // No default subsampling. Keep the upper middle element for even pair counts.
            const auto d = vcr::tifxyz::measureSpacing(surface.xyz().data(), surface.rows(), surface.cols());
            header["median_edge_rc_voxels"] = {d.rows ? Json(*d.rows) : Json(nullptr),
                                                d.cols ? Json(*d.cols) : Json(nullptr)};
        }
        std::cout << header.dump() << '\n';
        if (read) {
            emit(surface.xyz());
            emit(surface.valid());
        }
        for (const auto& grid : windows) {
            std::vector<float> xyz(std::size_t(grid.width) * grid.height * 3);
            surface.resample(grid, vcr::grid::Interpolation::Linear, xyz.data());
            emit(xyz);
        }
        if (!std::cout) throw std::runtime_error("output failed");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
