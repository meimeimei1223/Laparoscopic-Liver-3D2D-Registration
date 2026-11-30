# cmdr_engine: the registration engine (objective terms, CMA-ES driver) linked into p2reg.exe.
cmake_minimum_required(VERSION 3.16)
project(p2_engine LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 99)
get_filename_component(P2_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(ENG "${P2_ROOT}/engine")
set(COMMON "${P2_ROOT}/common")
set(TP "${P2_ROOT}/third_party")
if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    add_compile_options(/wd4819 /wd4005 /wd4267 /wd4244 /wd4996 /wd4458 /wd4312 /wd4305 /MP /utf-8)
    add_compile_options(/arch:AVX2)
endif()
find_package(OpenMP REQUIRED)
set(CMAES_DIR "${TP}/c-cmaes")
set(AAA_TP_SOURCES
    "${CMAES_DIR}/wrapper/hansen_cmaes_renamed.c"
    "${CMAES_DIR}/upstream/src/boundary_transformation.c"
    "${CMAES_DIR}/wrapper/cmaes_adapter.cpp")
set(AAA_COMMON_SOURCES
    "${COMMON}/src/obj_exporter.cpp"
    "${COMMON}/src/DepthToObjExport.cpp")
# The include order matters: the first match of a header name wins.
set(CMDR_INCLUDES
    "${ENG}"
    "${ENG}/shim"
    "${P2_ROOT}"
    "${COMMON}/src"
    "${COMMON}/registration"
    "${TP}/glm"
    "${TP}/nanoflann"
    "${TP}/eigen"
    "${TP}/stb"
    "${CMAES_DIR}")
set(CMDR_DEFINES WIN32 _WINDOWS GLEW_STATIC _USE_MATH_DEFINES NOMINMAX LSN_MODE_REGISTRATION)
function(cmdr_configure_target tgt)
    target_include_directories(${tgt} PUBLIC ${CMDR_INCLUDES})
    target_compile_definitions(${tgt} PUBLIC ${CMDR_DEFINES})
    target_link_libraries(${tgt} PUBLIC OpenMP::OpenMP_CXX OpenMP::OpenMP_C)
    if(MSVC)
        target_compile_options(${tgt} PRIVATE $<$<CONFIG:Release>:/O2 /Ob2 /Oi /Ot /GL> $<$<CONFIG:Debug>:/Od /Zi>)
        target_link_options(${tgt} PRIVATE $<$<CONFIG:Release>:/LTCG>)
        if("${CMAKE_STATIC_LINKER_FLAGS_RELEASE}" STREQUAL "")
            set(CMAKE_STATIC_LINKER_FLAGS_RELEASE "/LTCG" PARENT_SCOPE)
        endif()
    endif()
endfunction()
file(GLOB CMDR_HEADERS CONFIGURE_DEPENDS "${ENG}/engine/*.h")
add_library(cmdr_engine STATIC
    ${ENG}/src/Types.cpp ${ENG}/src/Target.cpp ${ENG}/src/Objective.cpp ${ENG}/src/Driver.cpp ${ENG}/src/Validate.cpp
    ${ENG}/src/Bridge.cpp
    ${AAA_TP_SOURCES} ${AAA_COMMON_SOURCES} ${CMDR_HEADERS})
cmdr_configure_target(cmdr_engine)
target_sources(cmdr_engine PRIVATE ${ENG}/src/MmEngine.cpp)
target_sources(cmdr_engine PRIVATE ${ENG}/src/RimTerm.cpp)
target_sources(cmdr_engine PRIVATE ${ENG}/src/Line3dTerm.cpp)
target_sources(cmdr_engine PRIVATE ${ENG}/src/ObjectiveFast.cpp)
target_sources(cmdr_engine PRIVATE ${ENG}/src/ObjCache.cpp)
