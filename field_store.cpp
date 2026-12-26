// SPDX-License-Identifier: MIT
// Create or verify a single-field VC3D project with the stock Villa libraries.
// Use only with your own freshly prepared field data. See PROJECT_BUILD.md.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include <openssl/sha.h>
#include <vc/core/types/ProjectDocument.hpp>
#include <vc/core/types/VolumePkg.hpp>
#include <vc/core/types/Volume.hpp>
#include <vc_object_store/objects/SurfaceCreate.hpp>
#include <vc_object_store/objects/SurfaceGrid.hpp>
#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <vc_object_store/Uuid.hpp>
#include <vc_reader/array.hpp>
#include <vc_reader/tifxyz.hpp>

namespace fs = std::filesystem;
namespace ob = vc::objects;
using Json = nlohmann::json;

static void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

static std::string digest(const std::vector<uint8_t>& bytes) {
    uint8_t out[SHA256_DIGEST_LENGTH];
    SHA256(bytes.data(), bytes.size(), out);
    std::ostringstream s;
    for (auto v : out) s << std::hex << std::setw(2) << std::setfill('0') << int(v);
    return s.str();
}

int main(int argc, char** argv) try {
    check(argc == 3, "Usage: field_store create|check FIELD_DIRECTORY");
    const bool create = std::string(argv[1]) == "create";
    check(create || std::string(argv[1]) == "check", "Unknown action");
    const auto root = fs::canonical(argv[2]);
    const auto spec = Json::parse(std::ifstream(root / "field.json"));
    const std::string sample = spec.at("sample"), volume = spec.at("volume");
    check(spec.at("format") == "villa-field-1" && sample.starts_with("PHerc") &&
          sample.find_first_not_of("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz") ==
              std::string::npos, "Unexpected field name or format");
    const auto path = root / (sample + ".vcproj"), store = root / "surfaces.vcobj";
    const auto grid = vcr::tifxyz::read((root / "local.tifxyz").string(), false);
    const auto title = grid.metadata().uuid;
    const Json scale = grid.metadata().document().at("scale");
    check(spec.at("surface") == title && spec.at("scale") == scale &&
          spec.at("local_shape_rc") == Json::array({grid.rows(),grid.cols()}), "Wrong reference");
    const auto uuid = ob::util::nameUuid("f01941ff-f81d-474a-9c32-333ea8860de7",
                                        "surface:" + volume + ":" + title);
    ob::OpenOptions options;
    options.author = "Papyrus surface transfer";
    options.hostnameOverride = "offline-builder";
    options.readerPoolSize = 1;
    if (create) {
        for (auto f : {path, store, fs::path(store.string()+"-wal"),
                       fs::path(store.string()+"-shm"), fs::path(store.string()+"-owner")})
            check(!fs::exists(f) && !fs::is_symlink(f), "Use a fresh field directory");
        {
            auto db = ob::ObjectStore::create(store, options);
            auto txn = db.write();
            const auto coords = ob::volumeCoordinates(volume, 1.);
            const ob::SurfaceProvenance provenance{"Papyrus surface transfer",
                {{"directory","local.tifxyz"},{"source",title}}, {}};
            auto record = ob::surfaceRecord(uuid, title, {"transfer"}, coords, provenance,
                                            Json::object());
            ob::SurfaceDetail detail;
            detail.gridWidth = grid.cols();
            detail.gridHeight = grid.rows();
            detail.scale = scale.get<std::array<double,2>>();
            record.surface = detail;
            ob::GeometryData data;
            data.kind = "surface";
            data.attributes = Json{{"scale",scale}}.dump();
            auto ptr = reinterpret_cast<const uint8_t*>(grid.xyz().data());
            data.arrays.push_back({"points","<f4",{grid.rows(),grid.cols(),3},
                                   {ptr,ptr+grid.xyz().size()*sizeof(float)}});
            db.upsertObject(txn, record);
            db.putGeometry(txn, uuid, data);
            txn.commit();
        }
        auto doc = vc::project::ProjectDocument::create(path, sample, store);
        auto saved = doc.data();
        saved["volumes"].push_back({{"location","ct.zarr"},{"tags",Json::array()}});
        saved["view"]["current_volume"] = volume;
        doc.replace(saved);
    }
    auto project = VolumePkg::open(path, {});
    const auto& doc = project->document();
    const auto& item = doc.data().at("stores").at(0);
    check(doc.data().at("stores").size() == 1 && item.at("location") == "surfaces.vcobj" &&
          fs::equivalent(doc.resolve(item["location"]),store) && !item.at("read_only").get<bool>(),
          "Expected one relative, editable store");
    for (const auto& kind : vc::project::ProjectDocument::kinds())
        check(doc.data().at("selections").at(kind) == item["id"], "Unexpected write target");
    check(project->volumeEntries().size() == 1 && project->volumeEntries().at(0).location == "ct.zarr" &&
          project->currentVolumeId() == volume && project->hasVolume(volume), "Wrong volume");
    auto v = project->volume(volume);
    auto frame = vc::project::annotationVolume(project.get(), *v);
    const auto shape = v->shape();
    check(frame.volume == volume && frame.scale == 1. && frame.voxelSizeUm.has_value() &&
          std::abs(v->voxelSize()-spec.at("voxel_um").get<double>()) < 1e-6 &&
          Json(shape) == spec.at("shape_zyx"), "Incorrect coordinates, dimensions or pitch");
    size_t count = 1;
    for (auto dim : shape) {
        check(dim > 0 && dim <= 640, "Unexpected field extent");
        count *= dim;
    }
    check(count <= 64*1024*1024, "Field too large");
    auto level = v->openLevel(0);
    std::vector<uint8_t> bytes(count, 247);
    level.array->read_many({{0,0,0}}, {{shape[0],shape[1],shape[2]}}, {bytes.data()});
    check(digest(bytes) == spec.at("ct_sha256").get<std::string>(), "CT byte mismatch");
    options.readOnly = true;
    auto db = ob::ObjectStore::open(store, options);
    auto txn = db.read();
    check(db.objectsByKind(txn,"surface").size() == 1, "Unexpected surface count");
    ob::LocalStoreReader read(db,txn);
    auto g = ob::readSurfaceGrid(read, uuid, frame.volume, frame.scale);
    // Stock TIFXYZ import rounds only its summary through cv::Vec2f.
    // Keep the live geometry scale comparison below exact.
    const Json rounded = scale.get<std::array<float, 2>>();
    check(g.rows == grid.rows() && g.columns == grid.cols() && g.record.name == title &&
          g.record.surface &&
          (Json(g.record.surface->scale) == scale || Json(g.record.surface->scale) == rounded) &&
          g.scale[0] == grid.metadata().scale[1] && g.scale[1] == grid.metadata().scale[0],
          "Incorrect surface identity or scale");
    check(g.points.size() == grid.xyz().size() &&
          !std::memcmp(g.points.data(), grid.xyz().data(), g.points.size()*sizeof(float)),
          "Grid point mismatch");
    check(g.valid.size() == grid.valid().size() &&
          std::all_of(g.valid.begin(),g.valid.end(),[](auto b){ return bool(b); }),
          "Expected fully supported controls");
    Json report{{"sample",sample},{"volume",volume},{"voxel_um",v->voxelSize()},
                {"surface_uuid",uuid},{"scale",scale},{"shape_zyx",shape},{"ct_bytes",count},
                {"ct_sha256",digest(bytes)},{"controls",g.valid.size()}};
    std::cout << report.dump(2) << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
