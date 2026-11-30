cmake_minimum_required(VERSION 3.16)
project(p2init CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
get_filename_component(CMDR_ROOT "${ZLREG_WORK_ROOT}" ABSOLUTE)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
find_package(OpenCV 4.13.0 EXACT REQUIRED)
add_library(p2_init SHARED src/p2init_entry.cpp src/p2init.cpp)
target_include_directories(p2_init PRIVATE ${OpenCV_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_compile_definitions(p2_init PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS CMDR_PROJECT_ROOT="${CMDR_ROOT}")
target_link_libraries(p2_init PRIVATE ${OpenCV_LIBS} bcrypt)
# Release: /O2 /Ob2 /DNDEBUG, default /arch (SSE2), /fp:precise
target_compile_options(p2_init PRIVATE /utf-8 /W3 /fp:precise /EHsc)
set_target_properties(p2_init PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
    RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/bin_debug
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
