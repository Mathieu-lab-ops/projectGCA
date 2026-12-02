cmake_minimum_required(VERSION 3.18)
project(cxr_augmentation LANGUAGES CXX)

option(CXR_ENABLE_CUDA "Build the CUDA backend" ON)
find_package(PNG 1.6 REQUIRED)

add_executable(cxr_augment src/main.cpp src/png_io.cpp src/transform.cpp)
target_compile_features(cxr_augment PRIVATE cxx_std_17)
target_link_libraries(cxr_augment PRIVATE PNG::PNG)
target_compile_options(cxr_augment PRIVATE
    "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-ffp-contract=off>"
    "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/fp:strict>"
)

if(CXR_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_sources(cxr_augment PRIVATE src/cuda_backend.cu)
    target_link_libraries(cxr_augment PRIVATE CUDA::cudart)
    target_compile_definitions(cxr_augment PRIVATE CXR_ENABLE_CUDA=1)
    set_target_properties(cxr_augment PROPERTIES
        CUDA_STANDARD 14 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Shared
    )
    target_compile_options(cxr_augment PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
endif()
