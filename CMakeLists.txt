cmake_minimum_required(VERSION 3.16)
project(YoloNcnn LANGUAGES CXX OBJCXX)

# 本地(macOS)构建用；GitHub Actions 直接用 clang++ 编译，不依赖这个文件。
# 用法：
#   cmake -B build-ios -G Xcode \
#     -DCMAKE_TOOLCHAIN_FILE=<ncnn>/toolchains/ios.toolchain.cmake \
#     -DIOS_PLATFORM=OS64 -DNCNN_ROOT=<ncnn>
#   cmake --build build-ios --config Release

if(NOT NCNN_ROOT)
    message(FATAL_ERROR "请传入 -DNCNN_ROOT=<ncnn 源码目录>")
endif()

add_library(YoloNcnn SHARED src/plugin.mm)

target_include_directories(YoloNcnn PRIVATE
    ${NCNN_ROOT}/src
    ${NCNN_ROOT}/build-ios/src
)

find_library(FOUNDATION Foundation)
find_library(UIKIT UIKit)
find_library(COREGRAPHICS CoreGraphics)

target_link_libraries(YoloNcnn PRIVATE
    ${NCNN_ROOT}/build-ios/src/libncnn.a
    ${FOUNDATION}
    ${UIKIT}
    ${COREGRAPHICS}
)

set_target_properties(YoloNcnn PROPERTIES
    OUTPUT_NAME "YoloNcnn"
    SUFFIX ".dylib"
    XCODE_ATTRIBUTE_IPHONEOS_DEPLOYMENT_TARGET "13.0"
)
