cmake_minimum_required(VERSION 3.20)
project(DefectVision)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)   # -O3. Without this CMake builds with no optimization at all.
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenCV REQUIRED)
find_package(Python COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

add_library(vision_core_lib STATIC
    cpp_core/preprocessor.cpp
    cpp_core/preprocess_cpu.cpp
    cpp_core/video_source.cpp
    cpp_core/capture_runner.cpp
    cpp_core/postprocess.cpp
    cpp_core/kalman.cpp
    cpp_core/tracker.cpp
    cpp_core/best_crop.cpp
    cpp_core/annotate.cpp
)
set_target_properties(vision_core_lib PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(vision_core_lib PUBLIC cpp_core/)
target_link_libraries(vision_core_lib PUBLIC ${OpenCV_LIBS})

pybind11_add_module(vision_core cpp_core/bindings.cpp cpp_core/bindings_tracker.cpp cpp_core/bindings_annotate.cpp)
target_link_libraries(vision_core PRIVATE vision_core_lib)

add_executable(test_video tools/test_video.cpp)
target_link_libraries(test_video vision_core_lib)