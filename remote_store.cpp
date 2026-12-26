// SPDX-License-Identifier: MIT
// Assemble and verify one single-volume, full-grid project. See REMOTE_PROJECT.md.
#include "remote_alias.hpp"
#include <vc/core/types/ProjectDocument.hpp>
#include <vc/core/types/Volume.hpp>
#include <vc/core/types/VolumePkg.hpp>
#include <vc_object_store/objects/SurfaceCreate.hpp>
#include <vc_object_store/objects/SurfaceGrid.hpp>
#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <vc_reader/array.hpp>
#include <vc_reader/tifxyz.hpp>
#include <openssl/sha.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
namespace ob = vc::objects;
namespace cat = vcr::catalog;
using Json = nlohmann::json;

static void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

static std::string digest(const std::vector<uint8_t>& bytes) {
    uint8_t out[SHA256_DIGEST_LENGTH];
    SHA256(bytes.data(), bytes.size(), out);
    std::ostringstream s;
    for (auto v : out) s << std::hex << std::setw(2) << std::setfill('0') << int(v);
    return s.str();
}

static std::string surfaceId(const std::string& volume, const std::string& title) {
    return ob::util::nameUuid("f01941ff-f81d-474a-9c32-333ea8860de7",
                              "surface:" + volume + ":" + title);
}

static auto source(const fs::path& root, const Json& row) {
    const std::string name = row.at("directory");
    require(fs::path(name).filename() == name && name.ends_with(".tifxyz"), "Unsafe source name");
    auto grid = vcr::tifxyz::read((root / "input" / name).string(), false);
    require(grid.metadata().uuid + ".tifxyz" == name &&
            Json::array({grid.rows(),grid.cols()}) == row.at("shape_rc") &&
            grid.metadata().document().at("scale") == row.at("scale"), "Wrong reference grid");
    return grid;
}

// The historical manifest remains the measured baseline. The new input is
// verified separately and added only to the transient list for this project.
static void plainGrid(const fs::path& root, const std::string& name) {
    require(name.ends_with(".tifxyz") && name.size()>7 &&
            name.find_first_not_of("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_.")
                ==std::string::npos, "Unsafe grid directory");
    const auto path=root/"input"/name;
    require(fs::is_directory(fs::symlink_status(path)), "Expected a local TIFXYZ directory");
    std::set<std::string> files{"meta.json","x.tif","y.tif","z.tif"};
    for (const auto& item : fs::directory_iterator(path))
        require(fs::is_regular_file(item.symlink_status()) &&
                files.erase(item.path().filename().string())==1, "Unexpected grid member");
    require(files.empty(), "Incomplete TIFXYZ");
}

static std::string xyzDigest(const std::vector<float>& values) {
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
    const auto* bytes=reinterpret_cast<const uint8_t*>(values.data());
    return digest({bytes,bytes+values.size()*sizeof(float)});
}

static Json returnedGrid(const fs::path& root, const Json& grids, const std::string& volume) {
    const auto row=Json::parse(std::ifstream(root/"returned-grid.json"));
    const std::string name=row.at("directory"), parent=row.at("parent_directory");
    const std::string hash=row.at("xyz_sha256");
    require(hash.size()==64 && hash.find_first_not_of("0123456789abcdef")==std::string::npos &&
            parent.ends_with(".tifxyz") &&
            name==fs::path(parent).stem().string()+"-field-"+hash.substr(0,12)+".tifxyz",
            "Unexpected returned grid identity");
    require(row.at("changed").is_number_unsigned() && row.at("changed")>=1 &&
            row.at("changed")<=625, "Invalid edit count");
    const Json* original=nullptr;
    std::set<std::string> ids;
    for (const auto& entry : grids) {
        const std::string directory=entry.at("directory");
        plainGrid(root,directory);
        require(ids.insert(surfaceId(volume,fs::path(directory).stem().string())).second,
                "Duplicate original surface");
        if (directory==parent) original=&entry;
    }
    require(original && !ids.contains(surfaceId(volume,fs::path(name).stem().string())),
            "Missing parent or duplicate returned surface");
    for (auto key : {"shape_rc","scale","retained"})
        require(row.at(key)==original->at(key), "Returned grid differs from parent layout");
    plainGrid(root,name);
    const auto before=source(root,*original), after=source(root,row);
    // Surface normalizes any negative triplet to a hole. Read the stored
    // samples as well, so a malformed sentinel cannot pass by normalization.
    vcr::tifxyz::Reader raw((root/"input"/name).string(),false);
    const auto points=raw.whole();
    require(points.xyz.size()==after.xyz().size() && xyzDigest(points.xyz)==hash &&
            !std::memcmp(points.xyz.data(),after.xyz().data(),points.xyz.size()*sizeof(float)),
            "Returned XYZ checksum or sentinel mismatch");
    require(before.valid()==after.valid(), "Returned grid changes validity");
    std::size_t changed=0, retained=0;
    for (std::size_t i=0;i<before.valid().size();++i) {
        const auto* a=before.xyz().data()+3*i;
        const auto* b=after.xyz().data()+3*i;
        retained+=bool(after.valid()[i]);
        if (!std::equal(a,a+3,b)) ++changed;
    }
    require(changed==row.at("changed") && retained==row.at("retained"),
            "Returned edit or validity count differs");
    return row;
}

static void addSurface(ob::ObjectStore& db, const fs::path& root, const Json& row,
                       const std::string& volume) {
    const auto grid = source(root, row);
    const auto title = grid.metadata().uuid;
    const auto uuid = surfaceId(volume,title);
    const ob::SurfaceProvenance provenance{"Papyrus surface transfer",
        {{"directory",row.at("directory")},{"source",title}}, {}};
    auto record = ob::surfaceRecord(uuid, title, {"transfer"}, ob::volumeCoordinates(volume,1.),
                                    provenance, Json::object());
    ob::SurfaceDetail detail;
    detail.gridWidth = grid.cols();
    detail.gridHeight = grid.rows();
    detail.scale = row.at("scale").get<std::array<double,2>>();
    record.surface = detail;
    ob::GeometryData data;
    data.kind = "surface";
    data.attributes = Json{{"scale",row.at("scale")}}.dump();
    const auto ptr = reinterpret_cast<const uint8_t*>(grid.xyz().data());
    data.arrays.push_back({"points","<f4",{grid.rows(),grid.cols(),3},
                           {ptr,ptr+grid.xyz().size()*sizeof(float)}});
    auto txn = db.write();
    db.upsertObject(txn,record);
    db.putGeometry(txn,uuid,data);
    txn.commit();
}

static Json nativeRead(const std::shared_ptr<VolumePkg>& project, const Json& b, bool catalog) {
    require(project->numberOfVolumes() == 1 && !project->entryResolutionDeferred(),
            "Remote volume unavailable");
    // Like VC3D, select the sole available volume if the remembered ID is absent.
    const auto volume = project->volume(project->volumeIDs().at(0));
    const auto frame = vc::project::annotationVolume(project.get(), *volume);
    const auto view = project->catalogView(volume->id());
    const std::string id = b.at(catalog ? "volume" : "url_id");
    require(volume->isRemote() && volume->remoteUrl() == b.at("url").get<std::string>() &&
            volume->baseScaleLevel() == 0 && volume->id() == id &&
            Json(volume->shape()) == b.at("shape_zyx") &&
            std::abs(volume->voxelSize()-b.at("pitch_um").get<double>()) < 1e-7 &&
            frame.volume == id && frame.scale == 1. && frame.voxelSizeUm &&
            std::abs(*frame.voxelSizeUm-volume->voxelSize()) < 1e-7, "Remote frame changed");
    if (catalog) require(view && view->source && view->level == 0 &&
                         view->sampleId == b.at("sample").get<std::string>() && view->volumeId == id,
                         "Catalog no longer resolves the source");
    auto level = volume->openLevel(0);
    const auto p = b.at("chunk_zyx").get<std::array<int,3>>();
    for (int i=0;i<3;++i)
        require(p[i]>=0 && p[i]<volume->shape()[i]/64, "Invalid witness chunk");
    std::vector<uint8_t> bytes(64*64*64,247), complete;
    level.array->read_many({{64*p[0],64*p[1],64*p[2]}},{{64,64,64}},{bytes.data()},
                           nullptr,false,nullptr,&complete);
    const auto hash = digest(bytes);
    require(complete.size()==1 && complete[0] && hash==b.at("sha256").get<std::string>() &&
            std::count_if(bytes.begin(),bytes.end(),[](auto v){return v!=0;})==b.at("nonzero"),
            "Incomplete read or changed decoded witness");
    return {{"volume_id",id},{"pitch_um",volume->voxelSize()},{"annotation_id",frame.volume},
            {"annotation_scale",frame.scale},{"shape_zyx",volume->shape()},{"chunk_zyx",p},
            {"sha256",hash},{"catalog",catalog},{"resolved_saved_id",project->hasVolume(project->currentVolumeId())}};
}

static void checkGraph(const ob::VolumeTransforms& graph, const std::string& a, const std::string& b) {
    auto result=graph.resolve(a,b);
    require(result.status==cat::TransformStatus::Resolved &&
            result.resolved().forward==ob::VolumeAffine::identity() &&
            result.resolved().inverse==ob::VolumeAffine::identity(), "Unexpected alias route");
}

int main(int argc, char** argv) try {
    require(argc==3, "Usage: remote_store create|compare|rejoin|check|live|direct ROOT");
    require(std::endian::native == std::endian::little, "Requires a little-endian CPU");
    const std::string mode=argv[1];
    const bool compare=mode=="compare", rejoin=mode=="rejoin";
    const bool create=mode=="create" || compare || rejoin, catalog=mode=="live", network=catalog || mode=="direct";
    require(network || create || mode=="check", "Unknown action");
    const auto root=fs::canonical(argv[2]), kit=root/"kit";
    if (rejoin) {
        for (const auto& p : {fs::path(argv[2]),kit,root/"input"})
            require(fs::is_directory(fs::symlink_status(p)), "Expected a plain staging directory");
        for (const auto& p : {root/"binding.json",kit/"manifest.json",root/"returned-grid.json"})
            require(fs::is_regular_file(fs::symlink_status(p)), "Expected a local descriptor");
    }
    const auto b=Json::parse(std::ifstream(root/"binding.json"));
    const auto m=Json::parse(std::ifstream(kit/"manifest.json"));
    const std::string sample=b.at("sample"), volume=b.at("volume"), url=b.at("url"), alt=b.at("url_id");
    require(sample.starts_with("PHerc") &&
            sample.find_first_not_of("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")==std::string::npos &&
            url.starts_with("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"+sample+"/volumes/"+volume+"-") &&
            url.ends_with(".zarr") && vcr::zarr::vc3dVolumeId(url)==alt &&
            m.at("sample")==sample && m.at("target")==volume &&
            m.at("grids").size()==b.at("stored_surfaces") &&
            m.at("counts").at("retained")==b.at("valid_controls"), "Project/source mismatch");
    const auto path=kit/(sample+".vcproj"), store=kit/"surfaces.vcobj";
    auto grids=m.at("grids");
    auto expected=b.at("valid_controls").get<std::size_t>();
    std::string returned;
    if (rejoin) {
        require(!fs::exists(store.string()+"-journal") && !fs::is_symlink(store.string()+"-journal"),
                "Unexpected store journal");
        const auto row=returnedGrid(root,grids,volume);
        returned=fs::path(row.at("directory").get<std::string>()).stem().string();
        expected+=row.at("retained").get<std::size_t>();
        grids.push_back(row);
    }
    ob::OpenOptions options;
    options.author="Papyrus surface transfer";
    options.hostnameOverride="offline-builder";
    options.readerPoolSize=1;
    if (create) {
        for (const auto& f : {path,store,fs::path(store.string()+"-wal"),
                              fs::path(store.string()+"-shm"),fs::path(store.string()+"-owner")})
            require(!fs::exists(f) && !fs::is_symlink(f),"Use a fresh staging directory");
        {
            auto db=ob::ObjectStore::create(store,options);
            for (const auto& row : m.at("grids")) addSurface(db,root,row,volume);
            if (rejoin) {
                {
                    auto txn=db.read();
                    require(!db.objectByUuid(txn,surfaceId(volume,returned)), "ID already present");
                }
                addSurface(db,root,grids.back(),volume);
            }
            if (compare) {
                auto txn=db.read();
                ob::LocalStoreReader reader(db,txn);
                require(db.volumeTransforms(txn).resolve(volume,alt).status==
                        cat::TransformStatus::Unavailable, "Control already has a route");
                for (const auto& row:m.at("grids")) {
                    const auto src=source(root,row);
                    const auto uuid=surfaceId(volume,src.metadata().uuid);
                    const auto g=ob::readSurfaceGrid(reader,uuid,volume,1.);
                    require(g.points.size()==src.xyz().size() &&
                            !std::memcmp(g.points.data(),src.xyz().data(),g.points.size()*sizeof(float)),
                            "Catalog control differs");
                    bool blocked=false;
                    try { (void)ob::readSurfaceGrid(reader,uuid,alt,1.); }
                    catch (const std::invalid_argument&) { blocked=true; }
                    require(blocked,"Unexpected URL binding before registration");
                }
            } else {
                registerSameGrid(db,volume,url,b);
            }
        }
        if (compare) {
            // Only the freshly created and closed scratch store may be copied.
            const auto wal=fs::path(store.string()+"-wal");
            require((!fs::exists(wal) || fs::file_size(wal)==0) &&
                    !fs::exists(store.string()+"-journal"),"Control is still journaled");
            require(fs::create_directory(root/"control"),"Control directory already exists");
            fs::copy_file(store,root/"control"/store.filename());
            auto db=ob::ObjectStore::open(store,options);
            registerSameGrid(db,volume,url,b);
        }
        auto doc=vc::project::ProjectDocument::create(path,sample,store);
        auto saved=doc.data();
        saved["volumes"].push_back({{"location",url},{"tags",Json::array({"vc-remote-auth:anonymous"})}});
        saved["view"]["current_volume"]=volume;
        doc.replace(saved);
    }
    if (compare) fs::copy_file(path,root/"control"/path.filename());
    const auto doc=vc::project::ProjectDocument::load(path);
    const auto& data=doc.data();
    const auto& item=data.at("stores").at(0);
    require(data.at("stores").size()==1 && item.at("location")=="surfaces.vcobj" &&
            fs::equivalent(doc.resolve(item["location"]),store) && !item.at("read_only").get<bool>() &&
            data.at("normal_grids").empty() && data.at("lasagna_datasets").empty() &&
            data.at("volumes")==Json::array({{{"location",url},{"tags",Json::array({"vc-remote-auth:anonymous"})}}}) &&
            data.at("view").at("current_volume")==volume,"Unexpected project entries");
    for (const auto& kind : vc::project::ProjectDocument::kinds())
        require(data.at("selections").at(kind)==item.at("id"),"Unexpected write target");
    vc::project::LoadOptions load;
    load.deferResolution=!network;
    load.failOnRemoteError=true;
    const std::string manifestUrl(cat::kDefaultManifestUrl);
    if (catalog) {
        auto cache=cat::catalogCacheFile(manifestUrl);
        // Same cached snapshot used by VC3D. Populate it if absent.
        if (!cat::cachedManifest(cache)) (void)cat::loadCatalog(manifestUrl,{cache,false,3600,45});
        load.catalog=cat::cachedManifest(cache);
        require(bool(load.catalog),"No local Open Data catalog after refresh");
    }
    auto package=VolumePkg::open(path,load);
    require(vc::project::usesAnonymousRemoteAuth(package->volumeEntries().at(0)) &&
            package->currentVolumeId()==volume,"Incorrect authentication or selection");
    Json report{{"sample",sample},{"mode",mode},{"volume",volume},{"url_id",alt}};
    if (network) {
        report["read"]=nativeRead(package,b,catalog);
        // CState builds its geometry transform graph at store-attachment time.
        if (auto snapshot=cat::cachedManifest(cat::catalogCacheFile(manifestUrl))) {
            auto graph=std::make_shared<cat::RegistrationGraph>();
            graph->addCatalog(*snapshot);
            options.catalogTransforms=graph;
        }
    }
    options.readOnly=true;
    auto db=ob::ObjectStore::open(store,options);
    auto txn=db.read();
    const auto graph=db.volumeTransforms(txn);
    const auto bad=vcr::zarr::vc3dVolumeId(url+".different.zarr");
    require(db.objectsByKind(txn,"volume_transform").size()==1 &&
            db.objectsByKind(txn,"volume_transform_choice").empty() &&
            db.objectsByKind(txn,"surface").size()==grids.size(),"Object count mismatch");
    checkGraph(graph,volume,alt);
    checkGraph(graph,alt,volume);
    require(graph.resolve(volume,bad).status==cat::TransformStatus::Unavailable,"Unexpected alias");
    ob::LocalStoreReader reader(db,txn);
    std::size_t count=0,slots=0,rejected=0;
    std::set<std::string> seen;
    for (const auto& row:grids) {
        const auto src=source(root,row);
        const auto title=src.metadata().uuid, uuid=surfaceId(volume,title);
        require(seen.insert(uuid).second,"Duplicate source");
        const auto valid=std::count_if(src.valid().begin(),src.valid().end(),[](auto v){return v!=0;});
        require(valid==row.at("retained"),"Validity count changed");
        count+=valid;
        slots+=src.valid().size();
        for (const auto& id : {volume,alt}) {
            auto g=ob::readSurfaceGrid(reader,uuid,id,1.);
            require(g.rows==src.rows() && g.columns==src.cols() && g.record.name==title &&
                    g.record.surface && g.record.surface->gridWidth==src.cols() &&
                    g.record.surface->gridHeight==src.rows() && Json(g.record.surface->scale)==row.at("scale") &&
                    g.scale[0]==src.metadata().scale[1] && g.scale[1]==src.metadata().scale[0] &&
                    g.record.createdHost=="offline-builder","Surface identity or scale mismatch");
            if (rejoin && title==returned)
                require(xyzDigest(g.points)==row.at("xyz_sha256").get<std::string>(),"Stored returned grid changed");
            require(g.points.size()==src.xyz().size() && !std::memcmp(g.points.data(),src.xyz().data(),
                    g.points.size()*sizeof(float)) && g.valid.size()==src.valid().size() &&
                    std::equal(g.valid.begin(),g.valid.end(),src.valid().begin(),
                        [](auto a,auto b){return bool(a)==bool(b);}),"Geometry or hole mask changed");
        }
        try { (void)ob::readSurfaceGrid(reader,uuid,bad); }
        catch (const std::invalid_argument&) { ++rejected; }
    }
    if (rejoin) report["returned_surface"]=returned;
    require(count==expected && rejected==seen.size(),"Unexpected validity or wrong-ID access");
    if (compare) {
        report["unlinked_catalog_surfaces"]=seen.size();
        report["unlinked_url_surfaces"]=0;
    }
    report["surfaces"]=seen.size();
    report["valid_controls"]=count;
    report["slots"]=slots;
    report["wrong_ids_rejected"]=rejected;
    report["catalog_graph"]=bool(options.catalogTransforms);
    std::cout<<report.dump(2)<<'\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
