# SPDX-License-Identifier: MIT
# CPU tools for the pinned Villa source tree. See ../PROJECT_BUILD.md.
cmake_minimum_required(VERSION 3.24)
project(surface_projects LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  message(FATAL_ERROR "This small build targets Linux with GCC and GNU ld.")
endif()
set(VILLA "" CACHE PATH "Villa source tree at 54e1f07a")
set(READER_BUILD "" CACHE PATH "Configured and built CPU vc_reader directory")
set(V "${VILLA}/volume-cartographer")
set(S "${VILLA}/vc_object_store")
set(R "${VILLA}/vc_reader")
foreach(f "${V}/core/src/VolumePkg.cpp" "${S}/src/CMakeLists.txt"
          "${R}/include/vc_reader/array.hpp" "${READER_BUILD}/include")
  if(NOT EXISTS "${f}")
    message(FATAL_ERROR "Missing ${f}. Check VILLA and READER_BUILD.")
  endif()
endforeach()
add_compile_options(-O0 -g0 -DNDEBUG -ffunction-sections -fdata-sections -fopenmp
                    -Wno-deprecated-enum-enum-conversion -Wno-deprecated-declarations)
add_link_options(-fopenmp -Wl,--gc-sections)
include_directories("${R}/include" "${READER_BUILD}/include" "${S}/include" "${V}/core/include")
link_directories("${READER_BUILD}")
# Configure only the two static storage targets. These interface declarations
# omit upstream dependency discovery. Headers come from the compiler search
# path and the three executable links below name the actual libraries.
foreach(lib vc_reader::catalog nlohmann_json::nlohmann_json OpenSSL::Crypto
            zstd::libzstd SQLite3::SQLite3 opencv_core)
  add_library(${lib} INTERFACE IMPORTED)
endforeach()
add_subdirectory("${S}/src" objects EXCLUDE_FROM_ALL)
target_precompile_headers(vc_objects PRIVATE <nlohmann/json.hpp> <filesystem> <algorithm>
  <optional> <string> <vector> <span> <format> <unordered_map> <unordered_set>)
set(core)
foreach(k CudaSampling QuadSurface QuadSurfaceStore Surface RemoteCacheSettings
          StoreSurfaces Volume ImageMat LoadJson RemoteUrl Logging SurfaceQuerySet Geometry
          VolumePkg ProjectDocument NormalGridVolume)
  list(APPEND core "${V}/core/src/${k}.cpp")
endforeach()
add_library(project_core STATIC ${core} "${S}/src/spatial/SurfaceIndex.cpp"
            "${S}/src/spatial/VertexIndex.cpp")
target_precompile_headers(project_core PRIVATE <nlohmann/json.hpp> <opencv2/core.hpp>
  <opencv2/imgproc.hpp> <algorithm> <format> <filesystem> <span> <vector>)
foreach(tool field_store remote_store harbor_edit)
  add_executable(${tool} "../${tool}.cpp")
  target_link_libraries(${tool} PRIVATE -Wl,--start-group project_core vc_objects vc_geometry
    vc_reader_native vc_reader_catalog vc_reader_sftp -Wl,--end-group boost_program_options
    opencv_calib3d opencv_imgproc -lopencv_core sqlite3 zstd lz4 curl crypto ssl tiff png jpeg z blosc blosc2)
endforeach()
target_include_directories(harbor_edit PRIVATE "${S}/src")
foreach(k geometry/GeometryExport geometry/SourceMetadata formats/GeometryOutput
          Tiff formats/TrackInput PackedTrackStore MemMap)
  target_sources(harbor_edit PRIVATE "${S}/src/${k}.cpp")
endforeach()
