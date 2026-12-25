// Binary bridge for demo.py. Link against Villa's unmodified vc_reader_native.
// stdout = one JSON header line, then native float32 XYZ, then optional validity bytes.
// Use as a subprocess on the same machine. No temporary files or cloud writes.
#include <vc_reader/tifxyz.hpp>
#include <iostream>
#include <algorithm>
#include <stdexcept>

template <typename T> void emit(const std::vector<T>& data) {
    std::cout.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
}

int main(int argc, char** argv) {
    try {
        if (argc != 2 && argc != 6)
            throw std::invalid_argument("usage: demo-villa LOCAL_GRID [row col cells samples_per_cell]");
        if (!std::filesystem::is_directory(argv[1]))
            throw std::invalid_argument("expected a local TIFXYZ directory");
        auto surface = vcr::tifxyz::read(argv[1]);
        nlohmann::json info = {{"shape", {surface.rows(), surface.cols()}},
                               {"scale", surface.metadata().scale}, {"uuid", surface.metadata().uuid}};
        if (argc == 2) {
            std::cout << info.dump() << '\n';
            emit(surface.xyz());
            emit(surface.valid());
        } else {
            const auto r = std::stoll(argv[2]), c = std::stoll(argv[3]);
            const auto cells = std::stoll(argv[4]), step = std::stoll(argv[5]);
            if (r < 0 || c < 0 || cells <= 0 || step <= 0 || cells > 8192 || step > 8192 ||
                cells * step > 8192 || r >= surface.rows() - cells || c >= surface.cols() - cells)
                throw std::invalid_argument("window exceeds local grid or output limit");
            const int n = static_cast<int>(cells * step + 1);
            // Restrict the interpolation domain to the chosen, complete patch.
            // Otherwise a sample exactly on the last UV row/column can select
            // a neighbouring quad outside the region and inherit its hole.
            const auto side = cells + 1;
            std::vector<float> patch(side * side * 3);
            std::vector<std::uint8_t> valid(side * side);
            for (auto row = 0; row < side; ++row) {
                const auto start = (r + row) * surface.cols() + c;
                std::copy_n(surface.xyz().data() + 3 * start, 3 * side, patch.data() + 3 * row * side);
                std::copy_n(surface.valid().data() + start, side, valid.data() + row * side);
            }
            vcr::tifxyz::Surface region(side, side, std::move(patch), std::move(valid), surface.metadata());
            vcr::grid::Raster raster{0, 0, 1.0 / step, 1.0 / step, n, n};
            std::vector<float> xyz(static_cast<std::size_t>(n) * n * 3);
            region.resample(raster, vcr::grid::Interpolation::Linear, xyz.data());
            info["raster"] = {n, n};
            std::cout << info.dump() << '\n';
            emit(xyz);
        }
        if (!std::cout) throw std::runtime_error("output failed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
