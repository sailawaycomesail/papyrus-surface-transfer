// SPDX-License-Identifier: MIT
// Offline geometry regression for trusted, closed, single-store VC3D project kits.
// Only the copied project and store are opened by Villa. No CT is resolved.
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <optional>
#include <string_view>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <vc/core/types/ProjectDocument.hpp>
#include <vc/core/types/VolumePkg.hpp>
#include <vc_object_store/Tiff.hpp>
#include <vc_object_store/objects/GeometryExport.hpp>
#include <vc_object_store/objects/SurfaceGrid.hpp>
#include <vc_reader/tifxyz.hpp>

namespace fs = std::filesystem;
namespace ob = vc::objects;
using Json = nlohmann::json;
using Grid = ob::SurfaceGrid;
using Version = ob::ObjectVersion;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 &&
              std::numeric_limits<float>::is_iec559);

namespace {
void check(bool ok, const std::string& message)
{
    if (!ok) throw std::runtime_error(message);
}

Json jsonFile(const fs::path& path)
{
    std::ifstream input(path);
    check(input.good(), "Cannot open JSON");
    return Json::parse(input);
}

void plainFile(const fs::path& path)
{
    check(fs::is_regular_file(fs::symlink_status(path)), "Expected a local, regular file");
}

struct Copy {
    fs::path project, store;
};

Copy copyKit(const fs::path& source, const fs::path& dest)
{
    plainFile(source);
    check(source.extension() == ".vcproj", "Expected a .vcproj");
    const auto doc = jsonFile(source);
    const auto& stores = doc.at("stores");
    check(stores.is_array() && stores.size() == 1 && !stores.at(0).at("read_only").get<bool>(),
          "Expected one writable store");
    const fs::path file(stores.at(0).at("location").get<std::string>());
    check(file == file.filename() && file.extension() == ".vcobj" &&
          file.string().find_first_of(":\\") == std::string::npos, "Expected sibling .vcobj");
    const auto store = source.parent_path() / file;
    plainFile(store);
    for (const auto* suffix : {"-wal", "-journal"}) {
        const fs::path sidecar(store.string() + suffix);
        if (fs::exists(sidecar)) {
            plainFile(sidecar);
            check(fs::file_size(sidecar) == 0, "Close and checkpoint the original store first");
        }
    }
    check(fs::create_directory(dest), "Use a new working directory");
    Copy copy{dest / source.filename(), dest / file};
    fs::copy_file(source, copy.project);
    fs::copy_file(store, copy.store);
    fs::permissions(copy.store, fs::perms::owner_write, fs::perm_options::add);
    return copy;
}

// Integer center first, nearest valid control in row-major order if it is a hole.
std::size_t center(const Grid& g)
{
    long long best = std::numeric_limits<long long>::max();
    std::size_t i = 0;
    for (std::int64_t r = 0; r < g.rows; ++r) {
        for (std::int64_t c = 0; c < g.columns; ++c) {
            const auto j = r * g.columns + c;
            const auto* p = g.points.data() + 3 * j;
            if (!g.valid.at(j)) {
                check(p[0] == -1 && p[1] == -1 && p[2] == -1, "Noncanonical hole");
                continue;
            }
            check(vcr::tifxyz::vertexValid(p), "Invalid coordinate");
            const auto dr = r - g.rows / 2, dc = c - g.columns / 2;
            const auto d = dr * dr + dc * dc;
            if (d < best) {
                best = d;
                i = j;
            }
        }
    }
    check(best != std::numeric_limits<long long>::max(), "Empty surface");
    return i;
}

struct Trial {
    Grid original;
    std::size_t i;
    float newZ;
    Version edited;
};

void checkRaw(const ob::StoreReader& reader, const Grid& grid, const std::string& volume)
{
    const auto coordinates = Json::parse(grid.record.meta).at("coordinates");
    check(coordinates.at("volume_uuid") == volume && coordinates.at("scale_factor") == 1.,
          "Expected a direct binding to the project volume at level zero");
    const auto geometry = reader.geometryRevision(grid.geometryRevision);
    check(geometry && geometry->arrays.size() == 1 && geometry->arrays[0].name == "points" &&
          geometry->arrays[0].dtype == "<f4", "Expected only float32 XYZ");
    check(grid.valid.size() == std::size_t(grid.rows * grid.columns) &&
          grid.points.size() == 3 * grid.valid.size(), "Unexpected grid length");
    const auto raw = reader.readGeometryArray(grid.geometryRevision, "points");
    check(raw.size() == grid.points.size() * sizeof(float) &&
          std::memcmp(raw.data(), grid.points.data(), raw.size()) == 0,
          "Expected untransformed raw XYZ including canonical holes");
}

void match(const Grid& expected, const Grid& actual, const float* newZ, std::size_t i)
{
    check(actual.rows == expected.rows && actual.columns == expected.columns &&
          actual.scale == expected.scale && actual.valid == expected.valid &&
          actual.record.uuid == expected.record.uuid && actual.record.name == expected.record.name &&
          actual.record.surface.has_value() == expected.record.surface.has_value() &&
          (!expected.record.surface || actual.record.surface->scale == expected.record.surface->scale),
          "Dimensions, scale, validity or identity changed");
    auto points = expected.points;
    if (newZ) points.at(3 * i + 2) = *newZ;
    check(actual.points.size() == points.size() &&
          !std::memcmp(points.data(), actual.points.data(), points.size() * sizeof(float)),
          "Unexpected XYZ change");
}

// Disk and ObjectStore scales are [column,row], vc_reader exposes [row,column].
void checkFile(const fs::path& path, const Grid& g, bool exported)
{
    check(fs::is_directory(fs::symlink_status(path)), "Expected local .tifxyz directory");
    for (const auto* file : {"meta.json", "x.tif", "y.tif", "z.tif"}) plainFile(path / file);
    const auto file = vcr::tifxyz::read(fs::absolute(path).string(), false);
    const auto& meta = file.metadata();
    check(file.rows() == g.rows && file.cols() == g.columns &&
          meta.scale[1] == g.scale[0] && meta.scale[0] == g.scale[1], "TIFXYZ shape or scale");
    check(file.xyz().size() == g.points.size() &&
          !std::memcmp(file.xyz().data(), g.points.data(), g.points.size() * sizeof(float)),
          "TIFXYZ XYZ mismatch");
    check(file.valid().size() == g.valid.size(), "TIFXYZ validity shape");
    std::array<double, 3> lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    for (std::size_t i = 0; i < g.valid.size(); ++i) {
        check(bool(file.valid()[i]) == bool(g.valid[i]), "TIFXYZ validity mismatch");
        if (!g.valid[i]) continue;
        for (int a = 0; a < 3; ++a) {
            const double value = g.points.at(3 * i + a);
            lo[a] = std::min(lo[a], value);
            hi[a] = std::max(hi[a], value);
        }
    }
    // Inspect stored float samples too, before any interpretation by the grid reader.
    check(!fs::exists(path / "mask.tif"), "Unexpected validity override");
    for (int axis = 0; axis < 3; ++axis) {
        const auto raw = readTiffSamples(path / (std::string(1, "xyz"[axis]) + ".tif"));
        check(raw.width == g.columns && raw.height == g.rows && raw.components == 1 &&
              raw.bits == 32 && raw.sampleFormat == SAMPLEFORMAT_IEEEFP &&
              raw.bytes.size() == g.valid.size() * sizeof(float), "Unexpected TIFF layout");
        for (std::size_t i = 0; i < g.valid.size(); ++i) {
            if (std::memcmp(raw.bytes.data() + i * sizeof(float), &g.points[3 * i + axis],
                            sizeof(float)) != 0)
                throw std::runtime_error("Uninterpreted TIFF sample mismatch");
        }
    }
    if (exported) {
        const auto data = jsonFile(path / "meta.json");
        check(meta.uuid == g.record.uuid && data.at("name") == g.record.name &&
              data.at("scale") == Json(g.scale) && data.at("bbox") == Json::array({lo, hi}) &&
              data.at("coordinates") == Json::parse(g.record.meta).at("coordinates") &&
              data.at("tiff_dimensions") == Json::array({g.columns, g.rows}),
              "Unexpected native export identity, scale or bounds");
    } else {
        check(meta.uuid == g.record.name, "Reference and surface have different names");
    }
}

using Address = std::array<std::size_t, 2>;

std::size_t indexValue(std::string_view text)
{
    std::size_t result{};
    const auto [ptr, ec] = std::from_chars(text.begin(), text.end(), result);
    check(ec == std::errc{} && ptr == text.end(), "Expected a nonnegative control index");
    return result;
}

Json run(const Copy& copy, const fs::path& reference, const std::optional<Address>& address)
{
    Json report{{"surfaces", Json::array()}, {"ct_resolved", false}};
    ob::OpenOptions options;
    options.author = "Surface edit test";
    options.hostnameOverride = "offline-test";
    options.readerPoolSize = 1;
    std::string volume, storeId;
    std::vector<Trial> trials;
    ob::RecordSelection original, edited;
    for (int stage = 0; stage < 3; ++stage) {
        vc::project::LoadOptions load;
        load.deferResolution = true;
        auto project = VolumePkg::open(copy.project, load);
        const auto& d = project->document();
        const auto& item = d.data().at("stores").at(0);
        check(fs::equivalent(d.resolve(item.at("location")), copy.store), "Store outside copy");
        for (const auto& kind : vc::project::ProjectDocument::kinds())
            check(d.data().at("selections").at(kind) == item.at("id"), "Unexpected store route");
        if (stage == 0) volume = project->currentVolumeId();
        check(!volume.empty() && project->currentVolumeId() == volume &&
              project->entryResolutionDeferred(), "Expected deferred project with a stable volume ID");

        auto db = ob::ObjectStore::open(copy.store, options);
        {
            auto tx = db.read();
            ob::LocalStoreReader reader(db, tx);
            auto records = db.objectsByKind(tx, "surface");
            if (stage == 0) {
                storeId = db.uuid(tx);
                report["store"] = storeId;
                report["attachment"] = item.at("id");
                report["volume"] = volume;
                check(!records.empty(), "No surfaces");
                std::sort(records.begin(), records.end(), [](const auto& a, const auto& b) {
                    return a.uuid < b.uuid;
                });
                for (const auto& obj : records) {
                    auto g = ob::readSurfaceGrid(reader, obj.uuid, volume, 1.);
                    checkRaw(reader, g, volume);
                    check(db.edgesOf(tx, obj.uuid, true).empty() && g.channels.empty(),
                          "This test requires isolated point grids without extra channels");
                    if (!reference.empty()) {
                        const fs::path name(obj.name + ".tifxyz");
                        check(name == name.filename(), "Unsafe surface name");
                        checkFile(reference.extension() == ".tifxyz" ? reference : reference / name,
                                  g, false);
                    }
                    std::size_t i;
                    if (address) {
                        const auto [r, c] = *address;
                        check(records.size() == 1 && r < std::size_t(g.rows) &&
                              c < std::size_t(g.columns), "Expected one field and an in-bounds control");
                        i = r * g.columns + c;
                        check(g.valid.at(i), "Requested control is missing");
                    } else {
                        i = center(g);
                    }
                    const float z = g.points.at(3 * i + 2), next = z + .5f;
                    check(next - z == .5f, "Cannot represent exact half voxel");
                    const auto holes = std::count(g.valid.begin(), g.valid.end(), 0);
                    report["surfaces"].push_back({
                        {"uuid", obj.uuid}, {"name", obj.name}, {"scale_xy", g.scale},
                        {"summary_scale_matches", bool(g.record.surface &&
                            g.record.surface->scale == g.scale)},
                        {"shape_rc", {g.rows, g.columns}}, {"holes", holes},
                        {"control_rc", {i / g.columns, i % g.columns}}, {"z_before", z},
                        {"z_edited", next}, {"version_before", g.reference().version}
                    });
                    original.emplace(obj.uuid, g.reference());
                    trials.push_back({std::move(g), i, next, {}});
                }
            } else {
                check(db.uuid(tx) == storeId && records.size() == trials.size(), "Store changed");
                const auto folder = copy.store.parent_path() / (stage == 1 ? "edited" : "restored");
                check(fs::create_directory(folder), "Export directory already exists");
                for (std::size_t j = 0; j < trials.size(); ++j) {
                    auto& t = trials[j];
                    const auto& before = t.original;
                    const auto& id = before.record.uuid;
                    auto g = ob::readSurfaceGrid(reader, id, volume, 1.);
                    checkRaw(reader, g, volume);
                    match(before, g, stage == 1 ? &t.newZ : nullptr, t.i);
                    const auto prior = stage == 1 ? before.reference() : t.edited;
                    auto previous = ob::readSurfaceGrid(reader, prior, volume, 1.);
                    match(before, previous, stage == 1 ? nullptr : &t.newZ, t.i);
                    check(g.reference().version == prior.version + 1, "Unexpected version advance");
                    if (stage == 1) {
                        t.edited = g.reference();
                        edited.emplace(id, t.edited);
                    } else {
                        check(g.geometryRevision == before.geometryRevision, "Payload not restored");
                    }
                    const auto file = folder / (id + ".tifxyz");
                    auto result = ob::exportGeometry(reader, id, file);
                    check(result == g.reference(), "Export selected wrong version");
                    checkFile(file, g, true);
                    report["surfaces"][j][stage == 1 ? "version_edited" : "version_restored"] =
                        result.version;
                }
            }
        }
        if (stage == 0) {
            auto tx = db.write(original);
            for (const auto& t : trials) {
                const auto* data = reinterpret_cast<const std::uint8_t*>(&t.newZ);
                ob::GeometryArrayEdit change{"points", static_cast<std::int64_t>(3 * t.i + 2),
                                             {data, data + sizeof(float)}};
                db.editGeometry(tx, t.original.record.uuid, {change}, t.original.geometryRevision);
            }
            tx.commit();
        } else if (stage == 1) {
            bool rejected = false;
            try {
                auto stale = db.write(original);
            } catch (const ob::TransactionConflict& error) {
                rejected = error.reason() == ob::TransactionConflict::Reason::Version;
            }
            check(rejected, "Expected stale version rejection");
            report["stale_write_rejected"] = true;
            auto tx = db.write(edited);
            for (const auto& t : trials)
                db.restoreObject(tx, t.original.record.uuid, t.original.reference());
            tx.commit();
        }
        db.checkpoint();
        // All native handles leave scope before the next stage reopens this copy.
    }
    report["reference_checked"] = !reference.empty();
    return report;
}
} // namespace

int main(int argc, char** argv) try {
    check(argc == 3 || argc == 4 || (argc == 7 && std::string_view(argv[4]) == "--at"),
          "Usage: harbor_edit PROJECT.vcproj NEW_WORK_DIR [REFERENCE [--at ROW COLUMN]]");
    std::optional<Address> address;
    if (argc == 7) address = Address{indexValue(argv[5]), indexValue(argv[6])};
    const auto kit = copyKit(fs::absolute(argv[1]), fs::absolute(argv[2]));
    std::cout << run(kit, argc >= 4 ? fs::absolute(argv[3]) : fs::path{}, address).dump(2) << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
