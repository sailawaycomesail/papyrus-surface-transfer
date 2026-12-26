// SPDX-License-Identifier: MIT
#pragma once
#include <vc_object_store/objects/ObjectStore.hpp>
#include <vc_object_store/objects/VolumeTransforms.hpp>
#include <vc_object_store/Uuid.hpp>
#include <vc_reader/zarr.hpp>
#include <nlohmann/json.hpp>
#include <stdexcept>

// Only for a fresh, private single-volume project. Both identifiers must have
// been checked against the same exact, canonical level-0 remote URI.
inline std::string registerSameGrid(vc::objects::ObjectStore& db,
                                    const std::string& canonical,
                                    const std::string& url,
                                    const nlohmann::json& proof) {
    namespace ob = vc::objects;
    const auto derived = vcr::zarr::vc3dVolumeId(url);
    if (url.empty() || url.back() == '/' || !url.ends_with(".zarr") ||
        !url.starts_with("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/") ||
        derived == canonical || proof.at("url") != url ||
        proof.at("volume") != canonical || proof.at("url_id") != derived ||
        url.find("/volumes/" + canonical + "-") == std::string::npos ||
        !proof.at("pitch_um").is_number() || proof.at("pitch_um").get<double>() <= 0.0 ||
        proof.at("shape_zyx").size() != 3 || proof.at("nonzero").get<int>() < 1 ||
        proof.at("baseline_catalog_surfaces") != proof.at("stored_surfaces") ||
        proof.at("baseline_direct_surfaces") != 0)
        throw std::invalid_argument("Missing or inconsistent native same-grid proof");
    const auto key=ob::util::nameUuid("09bbfb88-1f1a-453e-a956-d3cbbf2dac8e",
                                      "native-level-0:"+canonical+":"+derived);
    auto txn=db.write();
    if (!db.objectsByKind(txn,"volume_transform").empty() ||
        !db.objectsByKind(txn,"volume_transform_choice").empty() ||
        db.objectByUuid(txn,key))
        throw std::invalid_argument("Only fresh single-grid stores are supported");
    const auto result=db.registerVolumeTransform(txn,canonical,derived,ob::VolumeAffine::identity(),
        "Same level-0 grid: catalog and exact anonymous URL IDs",key);
    txn.commit();
    return result;
}
