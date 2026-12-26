// CPU-only, level-zero, unrotated vc_render_tifxyz sampling path for local crops.
// Build with the pinned Villa vc_reader library as described in BRIDGE_BUILD.md.
#include <vc_reader/tifxyz.hpp>
#include <vc_reader/zarr.hpp>

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
namespace grid = vcr::grid;
using Json = nlohmann::json;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
              std::endian::native == std::endian::little);

static void check(bool ok, const char* reason) {
    if (!ok) throw std::invalid_argument(reason);
}

template <class T> static T number(std::string_view s) {
    T x{};
    const auto end = s.data() + s.size();
    const auto r = std::from_chars(s.data(), end, x);
    check(r.ec == std::errc{} && r.ptr == end && std::isfinite(x), "invalid numeric argument");
    return x;
}

// Even inside the array, Zarr treats an absent chunk as fill. Require the
// complete local crop, including full padded boundary chunks, before sampling.
static std::uint64_t checkCrop(const fs::path& path, const vcr::zarr::ArrayMeta& m) {
    check(!m.v3 && m.shape.size() == 3 && m.chunks.size() == 3 && m.dtype == "|u1" &&
          m.separator == "." && m.order == "C" && m.compressor.is_null() && m.filters.is_null(),
          "expected local C-order ZYX uncompressed Zarr v2 |u1 with dot keys");
    std::int64_t extent[3];
    std::uint64_t count = 1;
    for (int i = 0; i < 3; ++i) {
        check(m.shape[i] > 0 && m.shape[i] <= (1LL << 24) && m.chunks[i] > 0,
              "invalid local array shape");
        extent[i] = 1 + (m.shape[i] - 1) / m.chunks[i];
        count *= extent[i];
        check(count <= 65536, "expected a local crop with at most 65536 chunks");
    }
    const auto size = m.chunkBytes();
    for (int z = 0; z < extent[0]; ++z)
        for (int y = 0; y < extent[1]; ++y)
            for (int x = 0; x < extent[2]; ++x) {
                auto key = std::to_string(z) + "." + std::to_string(y) + "." + std::to_string(x);
                check(fs::is_regular_file(path / key) && fs::file_size(path / key) == size,
                      "missing or truncated CT chunk in local crop");
            }
    return count;
}

// QuadSurface stores both scale and canvas center in float. The conversion
// back to the control grid is double. A generic tifxyz::fullRaster differs.
static double origin(int cells, int size, int first, float scale) {
    const float center = float(double(cells) / 2.0 / double(scale));
    const float screen = -0.5f * (float(size) - 1.0f) + float(first);
    return (double(screen) + double(center)) * double(scale);
}

static void writeFile(const fs::path& file, const char* data, std::size_t bytes) {
    std::ofstream out(file, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write(data, std::streamsize(bytes));
    out.close();
}

static void writeFloats(const fs::path& file, const std::vector<float>& a) {
    writeFile(file, reinterpret_cast<const char*>(a.data()), a.size() * sizeof(float));
}

int main(int argc, char** argv) {
    try {
        check(argc == 12, "usage: bridge-villa ZARR_ARRAY_PATH TIFXYZ_PATH ROW COL HEIGHT WIDTH "
                          "bicubic|linear N_SLICES STEP flip|keep OUTPUT_DIR");
        const fs::path dest(argv[11]);
        check(!fs::exists(dest), "output directory already exists");
        const int row = number<int>(argv[3]), col = number<int>(argv[4]);
        const int h = number<int>(argv[5]), w = number<int>(argv[6]), layers = number<int>(argv[8]);
        const float step = number<float>(argv[9]);
        const std::string mode = argv[7], sign = argv[10];
        check((mode == "bicubic" || mode == "linear") && (sign == "flip" || sign == "keep"),
              "invalid interpolation or normal orientation");
        check(row >= 0 && col >= 0 && h > 0 && w > 0 && layers > 0 && layers <= 4096 && step > 0 &&
              std::int64_t(h) * w <= 4194304 && std::int64_t(h) * w * layers <= 67108864,
              "invalid raster size, slice count or step");
        const auto pixels = std::size_t(h) * w;
        const auto volumePath = fs::canonical(argv[1]), gridPath = fs::canonical(argv[2]);
        check(fs::is_regular_file(volumePath / ".zarray") && fs::is_regular_file(gridPath / "meta.json"),
              "local Zarr array and TIFXYZ directory required");
        vcr::zarr::OpenOptions open;
        open.threads = 1;
        open.offline = true;
        open.cacheWrites = false;
        open.memoryCache = std::make_shared<vcr::MemoryCache>(64 * 1024 * 1024);
        auto volume = vcr::zarr::openArray(volumePath.string(), open);
        const auto chunks = checkCrop(volumePath, volume.meta);
        const auto src = vcr::tifxyz::read(gridPath.string());
        const auto& meta = src.metadata();
        check(!meta.extra.contains("components") || meta.extra.at("components").empty(),
              "expected a single-piece TIFXYZ without component ranges");
        const auto shape = src.fullShape();
        const float sy = float(meta.scale[0]), sx = float(meta.scale[1]);
        check(sy > 0 && sx > 0 && std::isfinite(sy) && std::isfinite(sx) &&
              shape[0] <= (1 << 24) && shape[1] <= (1 << 24) &&
              row <= shape[0] - h && col <= shape[1] - w, "raster outside full canvas");
        const grid::Raster raster{origin(src.cols(), shape[1], col, sx),
                                  origin(src.rows(), shape[0], row, sy), sx, sy, w, h};
        grid::SurfaceOptions options;
        options.interpolation = grid::interpolationNamed(mode);
        options.vertexNormals = mode == "linear";
        options.patchNormalFallback = true;
        const grid::Vertices vertices{src.xyz().data(), int(src.rows()), int(src.cols()),
                                      std::size_t(src.cols()) * 3, nullptr, src.valid().data()};
        const grid::Surface surface(vertices, options);
        std::vector<float> xyz(3 * pixels), normal(3 * pixels), offsets(layers);
        surface.resample(raster, xyz.data(), normal.data());
        const bool flip = sign == "flip";
        if (flip) for (auto& v : normal) v = -v;
        grid::Request request;
        request.levels.resize(1);
        request.levels[0].array = volume.array.get();
        request.levels[0].type = volume.meta.type;
        request.order = 1;
        request.reportInside = true;
        request.offsets.resize(layers);
        for (int k = 0; k < layers; ++k) {
            offsets[k] = float((k - 0.5 * (layers - 1)) * double(step));
            check(std::isfinite(offsets[k]), "nonfinite slice offset");
            request.offsets[k] = flip ? -offsets[k] : offsets[k];
        }
        auto result = grid::sample(surface, raster, request);
        check(result.values.size() == pixels * layers && result.inside.size() == pixels,
              "unexpected native result shape");
        // reportInside aggregates all layers. At a volume boundary ask the
        // same sampler for each depth's footprint, preserving the in-bounds
        // layers of partial rays. Surface holes already come back as NaN.
        std::size_t missingRays = 0, outside = 0;
        bool boundary = false;
        for (std::size_t p = 0; p < pixels; ++p) {
            if (!std::isfinite(xyz[3*p]) || !std::isfinite(normal[3*p])) ++missingRays;
            else if (!result.inside[p]) boundary = true;
        }
        if (boundary) {
            auto one = request;
            for (int k = 0; k < layers; ++k) {
                one.offsets = {request.offsets[k]};
                const auto at = grid::sample(surface, raster, one);
                for (std::size_t p = 0; p < pixels; ++p) {
                    float& value = result.values[std::size_t(k) * pixels + p];
                    if (!at.inside[p] && std::isfinite(value)) {
                        value = std::numeric_limits<float>::quiet_NaN();
                        ++outside;
                    }
                }
            }
        }
        const auto missing = std::count_if(result.values.begin(), result.values.end(),
                                           [](float v) { return !std::isfinite(v); });
        if (missing || missingRays)
            std::cerr << "warning: " << missingRays << " missing rays, " << missing
                      << " missing samples including " << outside << " outside the CT crop\n";
        const Json report = {
            {"villa_commit", "54e1f07ad8097953035351f4b1db834ee1d59c99"}, {"level", 0},
            {"shape_chw", {layers,h,w}}, {"origin_rc", {row,col}}, {"full_shape_rc", shape},
            {"grid_shape_rc", {src.rows(),src.cols()}}, {"scale_rc", meta.scale},
            {"raster_origin_rc", {raster.y0,raster.x0}}, {"raster_step_rc", {raster.sy,raster.sx}},
            {"volume_shape_zyx", volume.meta.shape}, {"chunks_zyx", volume.meta.chunks},
            {"chunks_checked", chunks}, {"interpolation", mode}, {"order", 1},
            {"flip", flip}, {"step", step}, {"offsets", offsets}, {"request_offsets", request.offsets},
            {"missing_rays", missingRays}, {"missing_samples", missing}, {"outside_samples", outside},
            {"dtype", "<f4"}, {"geometry_layout", "HWC XYZ"}, {"slices_layout", "CHW"},
            {"position", "xyz + offsets[k] * normal"}, {"unsupported", "NaN"}
        };
        check(fs::create_directory(dest), "output directory already exists");
        writeFloats(dest / "slices.f32", result.values);
        writeFloats(dest / "xyz.f32", xyz);
        writeFloats(dest / "normal.f32", normal);
        const auto text = report.dump(2) + "\n";
        writeFile(dest / "meta.json", text.data(), text.size());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "bridge-villa: " << e.what() << '\n';
        return 1;
    }
}
