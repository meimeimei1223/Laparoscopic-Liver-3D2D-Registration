# zlreg: the C++ application of the paper (registration of a preoperative liver model to a laparoscopic frame; initial pose; STL export).
# Same sources, compiler flags, defines and include order as the build used for the paper; only the folder locations are options.
#   cmake -S cpp -B build -G "Visual Studio 17 2022" -A x64 -DZLREG_WORK_ROOT=<work root> -DZLREG_WIN_DEPS=<deps>/win_deps -DOpenCV_DIR=<opencv>/build
#   cmake --build build --config Release --target zlreg
# The optional FEM module (external/fem, not published; see docs/FEM.md) is built when its folder is present and ZLREG_BUILD_FEM is ON.
cmake_minimum_required(VERSION 3.16)
project(zlreg CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(ZLREG_WORK_ROOT "${CMAKE_SOURCE_DIR}/../work" CACHE PATH "work root: inputs and outputs; the relative paths of the configs are resolved against it")
set(ZLREG_WIN_DEPS "${CMAKE_SOURCE_DIR}/../deps/win_deps" CACHE PATH "GLEW 2.2.0 + GLFW 3.4: includes/ (GL/glew.h, GLFW/glfw3.h) and lib/ (glew32s.lib, glfw3_mt.lib)")
set(OpenCV_DIR "${CMAKE_SOURCE_DIR}/../deps/opencv/build" CACHE PATH "OpenCV 4.13.0, official Windows build (the folder with OpenCVConfig.cmake)")
option(ZLREG_BUILD_FEM "build the optional FEM module external/fem when it is present" ON)
get_filename_component(CMDR_ROOT "${ZLREG_WORK_ROOT}" ABSOLUTE)
set(TP ${CMAKE_SOURCE_DIR}/third_party)
set(IMGUI_DIR ${TP}/imgui)
set(APPSRC ${CMAKE_SOURCE_DIR}/app)
set(COMMON ${CMAKE_SOURCE_DIR}/common)
if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/wd4819;/wd4005;/wd4267;/wd4244;/wd4996;/wd4305;/wd4312;/wd4458;/MP;/utf-8>")
endif()
add_subdirectory(engine)
add_subdirectory(view)
add_subdirectory(init)
set(P2_FEM_DIR "${CMAKE_SOURCE_DIR}/../external/fem")
if(ZLREG_BUILD_FEM AND EXISTS "${P2_FEM_DIR}/CMakeLists.txt")
    add_subdirectory(${P2_FEM_DIR} ${CMAKE_BINARY_DIR}/external_fem)
    set(P2_WITH_FEM ON)
    message(STATUS "zlreg: FEM module found in external/fem: p2_bcf, p2_mesh, p2_bcfprep are built")
else()
    set(P2_WITH_FEM OFF)
    message(STATUS "zlreg: no FEM module (external/fem absent or ZLREG_BUILD_FEM=OFF): the FEM commands are not built (docs/FEM.md)")
endif()
file(GLOB APP_SRC CONFIGURE_DEPENDS ${APPSRC}/*.cpp)
file(GLOB APP_HDR CONFIGURE_DEPENDS ${APPSRC}/*.h)
add_executable(zlreg
    ${APP_SRC}
    ${APP_HDR}
    ${CMAKE_SOURCE_DIR}/src/zlreg_main.cpp
    ${CMAKE_SOURCE_DIR}/src/p2_stl.cpp
    ${CMAKE_SOURCE_DIR}/src/p2_row.cpp
    ${CMAKE_SOURCE_DIR}/src/p2_gui.cpp
    ${CMAKE_SOURCE_DIR}/src/gui/zl_gui.cpp
    ${CMAKE_SOURCE_DIR}/src/zl_source.cpp
    ${CMAKE_SOURCE_DIR}/src/p2_init_gl.cpp
    ${IMGUI_DIR}/imgui.cpp ${IMGUI_DIR}/imgui_draw.cpp ${IMGUI_DIR}/imgui_tables.cpp ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp
)
set_source_files_properties(${APPSRC}/main.cpp PROPERTIES COMPILE_DEFINITIONS main=reg_main)
target_include_directories(zlreg PRIVATE
    ${APPSRC}
    ${COMMON}/src
    ${TP}/stb ${TP}/glm ${TP}/eigen ${TP}/nanoflann
    ${IMGUI_DIR} ${IMGUI_DIR}/backends
    ${ZLREG_WIN_DEPS}/includes
    ${CMAKE_SOURCE_DIR}/engine
    ${CMAKE_SOURCE_DIR})
target_compile_definitions(zlreg PRIVATE GLEW_STATIC _USE_MATH_DEFINES NOMINMAX _CRT_SECURE_NO_WARNINGS
    CMDR_PROJECT_ROOT="${CMDR_ROOT}")
target_link_directories(zlreg PRIVATE ${ZLREG_WIN_DEPS}/lib)
target_link_libraries(zlreg PRIVATE opengl32 glew32s glfw3_mt gdi32 user32 shell32 ole32 uuid)
find_package(OpenCV 4.13.0 EXACT REQUIRED)   # zlreg source: the undistortion of the frames and of the 2D annotation
target_include_directories(zlreg PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(zlreg PRIVATE ${OpenCV_LIBS})
add_dependencies(zlreg cmdr_engine)
target_link_libraries(zlreg PRIVATE p2_view p2_init)
add_custom_command(TARGET zlreg POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:p2_view> $<TARGET_FILE:p2_init> $<TARGET_FILE_DIR:zlreg>
    COMMAND ${CMAKE_COMMAND} -E copy ${OpenCV_DIR}/x64/vc16/bin/opencv_world4130.dll $<TARGET_FILE_DIR:zlreg>)
if(P2_WITH_FEM)
    target_compile_definitions(zlreg PRIVATE P2_WITH_FEM)
    target_link_libraries(zlreg PRIVATE p2_bcf p2_mesh p2_bcfprep)
    add_custom_command(TARGET zlreg POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:p2_bcf> $<TARGET_FILE:p2_mesh> $<TARGET_FILE:p2_bcfprep> $<TARGET_FILE_DIR:zlreg>
        COMMAND ${CMAKE_COMMAND} -E copy ${P2_OPEN3D_DIR}/bin/Open3D.dll ${P2_OPEN3D_DIR}/bin/tbb12.dll $<TARGET_FILE_DIR:zlreg>)
endif()
target_link_libraries(zlreg PRIVATE $<TARGET_FILE:cmdr_engine>)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(zlreg PRIVATE OpenMP::OpenMP_CXX)
endif()
if(MSVC)
    target_compile_options(zlreg PRIVATE $<$<CONFIG:Release>:/O2 /Oi /Ot>)
    target_link_options(zlreg PRIVATE /SUBSYSTEM:CONSOLE $<$<CONFIG:Release>:/LTCG>)
endif()
set_target_properties(zlreg PROPERTIES
    OUTPUT_NAME zlreg
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
    RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/bin
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO ${CMAKE_BINARY_DIR}/bin)
