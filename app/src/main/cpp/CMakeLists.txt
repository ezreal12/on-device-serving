cmake_minimum_required(VERSION 3.22)

project(ondevice_llm C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (DEFINED ONDEVICE_NDK)
    message(STATUS "ondevice_llm: NDK path from Gradle = ${ONDEVICE_NDK}")
endif()

# llama.cpp build scope: inference library only.
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP      OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI       OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_HTML     OFF CACHE BOOL "" FORCE)

# Group E build switches (E-1..E-3). Each is an app-level CMake cache variable so a
# baseline APK can be produced with -DONDEVICE_E1_KLEIDIAI=OFF (etc.) without touching
# the vendored llama.cpp tree (B-logic.md:7, A-settings-flags.md:34). Defaults are the
# treatment values; every switch also forces the matching ggml cache variable OFF so a
# stale CMake cache cannot leak the baseline value into a treatment build.
option(ONDEVICE_E1_KLEIDIAI "E-1: ggml CPU KleidiAI kernels" ON)
option(ONDEVICE_E2_LTO      "E-2: ggml link-time optimization" ON)
option(ONDEVICE_E3_OPENMP   "E-3: ggml OpenMP (+ libomp runtime)" ON)

# E-1 KleidiAI. ggml default is OFF (llama.cpp/ggml/CMakeLists.txt:153).
if (ONDEVICE_E1_KLEIDIAI)
    set(GGML_CPU_KLEIDIAI ON CACHE BOOL "" FORCE)
else()
    set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)
endif()

# E-2 LTO. ggml default is OFF (llama.cpp/ggml/CMakeLists.txt:124).
if (ONDEVICE_E2_LTO)
    set(GGML_LTO ON CACHE BOOL "" FORCE)
else()
    set(GGML_LTO OFF CACHE BOOL "" FORCE)
endif()

# E-3 OpenMP. Baseline is app-forced OFF because the NDK ships no libomp in the
# sysroot; the treatment branch turns ggml OpenMP on and supplies the runtime.
# GGML_OPENMP_FETCH is NOT usable here: ggml/src/CMakeLists.txt:225-232 raises
# FATAL_ERROR unless the host is WIN32 + Clang, and it fetches libomp.dll/libomp.lib
# (Windows binaries). Android instead links the NDK's prebuilt aarch64 libomp.so
# copied into cpp/jni/libomp/ and packaged into the APK, with a local omp.h shim.
set(ONDEVICE_LIBOMP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/jni/libomp")
set(ONDEVICE_LIBOMP_INCLUDE "${ONDEVICE_LIBOMP_ROOT}/include")
set(ONDEVICE_LIBOMP_SO "${ONDEVICE_LIBOMP_ROOT}/arm64-v8a/libomp.so")

if (ONDEVICE_E3_OPENMP)
    set(GGML_OPENMP ON CACHE BOOL "" FORCE)
    set(GGML_OPENMP_FETCH OFF CACHE BOOL "" FORCE)
    if (ANDROID_ABI STREQUAL "arm64-v8a" AND EXISTS "${ONDEVICE_LIBOMP_SO}" AND EXISTS "${ONDEVICE_LIBOMP_INCLUDE}/omp.h")
        # Seed FindOpenMP so it does not run a try_compile that would fail
        # (the NDK sysroot has no omp.h). -fopenmp still produces the calls;
        # the runtime comes from the packaged libomp.so below.
        set(OpenMP_C_FLAGS        "-fopenmp" CACHE STRING "" FORCE)
        set(OpenMP_CXX_FLAGS      "-fopenmp" CACHE STRING "" FORCE)
        set(OpenMP_C_LIB_NAMES    "omp"      CACHE STRING "" FORCE)
        set(OpenMP_CXX_LIB_NAMES  "omp"      CACHE STRING "" FORCE)
        set(OpenMP_omp_LIBRARY    "${ONDEVICE_LIBOMP_SO}" CACHE FILEPATH "" FORCE)
        set(OpenMP_C_INCLUDE_DIR   "${ONDEVICE_LIBOMP_INCLUDE}" CACHE PATH "" FORCE)
        set(OpenMP_CXX_INCLUDE_DIR "${ONDEVICE_LIBOMP_INCLUDE}" CACHE PATH "" FORCE)
        set(OpenMP_C_SPEC_DATE    "201511" CACHE INTERNAL "" FORCE)
        set(OpenMP_CXX_SPEC_DATE  "201511" CACHE INTERNAL "" FORCE)
        set(OpenMP_FOUND TRUE)
        set(OpenMP_C_FOUND TRUE)
        set(OpenMP_CXX_FOUND TRUE)
        message(STATUS "ondevice_llm: E-3 OpenMP ON (libomp=${ONDEVICE_LIBOMP_SO})")
    else()
        message(WARNING "ondevice_llm: E-3 OpenMP ON but ${ONDEVICE_LIBOMP_SO} or omp.h is missing; OpenMP will fall back OFF")
        set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
    endif()
else()
    set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
    set(GGML_OPENMP_FETCH OFF CACHE BOOL "" FORCE)
endif()
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)

# OpenCL backend (opt-in, default OFF).
# The NDK has no CL headers and no libOpenCL.so. Headers come from Khronos
# OpenCL-Headers; linking uses a link-only stub whose SONAME is libOpenCL.so.
# The stub exports the cl* names only to satisfy the linker (--no-undefined);
# at runtime they must come from /vendor/lib64/libOpenCL.so.
# This is not enough on its own: the app manifest also needs
#   <uses-library android:name="libOpenCL.so" android:required="false"/>
# Without it dlopen fails with "library libOpenCL.so not found" and the whole
# JNI library fails to load (measured on the target device).
option(ONDEVICE_OPENCL "Build ggml OpenCL backend (opt-in; also needs uses-library in the manifest)" ON)
set(ONDEVICE_OPENCL_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/OpenCL-Headers")
set(ONDEVICE_OPENCL_STUB "${CMAKE_CURRENT_SOURCE_DIR}/third_party/opencl-stub/arm64-v8a/libOpenCL_linkstub.so")

if (ONDEVICE_OPENCL AND EXISTS "${ONDEVICE_OPENCL_HEADERS}/CL/cl.h" AND EXISTS "${ONDEVICE_OPENCL_STUB}")
    set(GGML_OPENCL ON CACHE BOOL "" FORCE)
    set(GGML_OPENCL_EMBED_KERNELS ON CACHE BOOL "" FORCE)
    set(GGML_OPENCL_USE_ADRENO_KERNELS ON CACHE BOOL "" FORCE)
    set(OpenCL_INCLUDE_DIR "${ONDEVICE_OPENCL_HEADERS}" CACHE PATH "" FORCE)
    set(OpenCL_LIBRARY "${ONDEVICE_OPENCL_STUB}" CACHE FILEPATH "" FORCE)
    message(STATUS "ondevice_llm: OpenCL backend ON (headers=${ONDEVICE_OPENCL_HEADERS})")
else()
    # Force OFF so a stale cache entry cannot keep the backend enabled.
    set(GGML_OPENCL OFF CACHE BOOL "" FORCE)
    message(STATUS "ondevice_llm: OpenCL backend OFF (ONDEVICE_OPENCL=${ONDEVICE_OPENCL})")
endif()

# Hexagon (HTP/NPU) backend (opt-in, default ON because the SDK is present at
# <repo>\.tools\Hexagon_SDK\6.7.0.0 on this machine).
# ggml-hexagon builds libggml-hexagon.so (host side) and, through ExternalProject,
# the DSP skels libggml-htp-v{73,75,79,81,85}.so.
# HEXAGON_SDK_ROOT must be an existing directory or the ggml-hexagon subdirectory
# stops the configure step with FATAL_ERROR (ggml/src/ggml-hexagon/CMakeLists.txt:4-6).
option(ONDEVICE_HEXAGON "Build ggml Hexagon (HTP) backend" ON)
set(ONDEVICE_HEXAGON_SDK_ROOT   "${HEXAGON_SDK_ROOT}"   CACHE PATH "Hexagon SDK root (falls back to $ENV{HEXAGON_SDK_ROOT})")
set(ONDEVICE_HEXAGON_TOOLS_ROOT "${HEXAGON_TOOLS_ROOT}" CACHE PATH "Hexagon Tools root (falls back to $ENV{HEXAGON_TOOLS_ROOT}, then hexagon_sdk.json)")
if (NOT ONDEVICE_HEXAGON_SDK_ROOT)
    set(ONDEVICE_HEXAGON_SDK_ROOT "$ENV{HEXAGON_SDK_ROOT}" CACHE PATH "Hexagon SDK root" FORCE)
endif()
if (NOT ONDEVICE_HEXAGON_TOOLS_ROOT)
    set(ONDEVICE_HEXAGON_TOOLS_ROOT "$ENV{HEXAGON_TOOLS_ROOT}" CACHE PATH "Hexagon Tools root" FORCE)
endif()

if (ONDEVICE_HEXAGON)
    if (NOT IS_DIRECTORY "${ONDEVICE_HEXAGON_SDK_ROOT}")
        message(FATAL_ERROR
            "ondevice_llm: ONDEVICE_HEXAGON=ON but HEXAGON_SDK_ROOT='${ONDEVICE_HEXAGON_SDK_ROOT}' is not a directory. Pass -DHEXAGON_SDK_ROOT=<path> or set the HEXAGON_SDK_ROOT environment variable.")
    endif()
    if (ONDEVICE_HEXAGON_TOOLS_ROOT AND NOT IS_DIRECTORY "${ONDEVICE_HEXAGON_TOOLS_ROOT}")
        message(FATAL_ERROR
            "ondevice_llm: HEXAGON_TOOLS_ROOT='${ONDEVICE_HEXAGON_TOOLS_ROOT}' is not a directory. Pass -DHEXAGON_TOOLS_ROOT=<path>, set the environment variable, or leave it empty so ggml-hexagon can read it from hexagon_sdk.json (ggml/src/ggml-hexagon/CMakeLists.txt:8-18).")
    endif()
    # ggml-hexagon reads these two cache variables directly, so set them before
    # add_subdirectory(llama.cpp) and force them so a stale cache cannot win.
    set(HEXAGON_SDK_ROOT   "${ONDEVICE_HEXAGON_SDK_ROOT}"   CACHE PATH "" FORCE)
    set(HEXAGON_TOOLS_ROOT "${ONDEVICE_HEXAGON_TOOLS_ROOT}" CACHE PATH "" FORCE)
    set(GGML_HEXAGON ON CACHE BOOL "" FORCE)
    message(STATUS "ondevice_llm: Hexagon backend ON (SDK=${HEXAGON_SDK_ROOT}, TOOLS=${HEXAGON_TOOLS_ROOT})")
else()
    # Force OFF so a stale cache entry cannot keep the backend enabled.
    set(GGML_HEXAGON OFF CACHE BOOL "" FORCE)
    message(STATUS "ondevice_llm: Hexagon backend OFF (ONDEVICE_HEXAGON=${ONDEVICE_HEXAGON})")
endif()
# Python3 is required by ggml-opencl (kernel embedding). CMake picked a shell
# wrapper named python3 that it cannot execute, so pin the real interpreter.
find_program(ONDEVICE_PYTHON3 NAMES python.exe python3.exe python python3)
if (ONDEVICE_PYTHON3)
    set(Python3_EXECUTABLE "${ONDEVICE_PYTHON3}" CACHE FILEPATH "" FORCE)
    message(STATUS "ondevice_llm: Python3_EXECUTABLE=${ONDEVICE_PYTHON3}")
endif()

# 16 KB page size support (Android 15+). Every shared library shipped in the
# APK must have LOAD segments aligned to 16384 bytes, otherwise the platform
# shows the "app does not support 16 KB page sizes" warning on launch.
# This must precede add_subdirectory(llama.cpp) so the option propagates to
# llama, ggml and its backends as well as ondevice_llm below.
add_link_options(-Wl,-z,max-page-size=16384)

# hexagon_fun.cmake (included by ggml-hexagon) reads PREBUILT_LIB_DIR with
# string(FIND <value> ...) at include time (lines 100-107). ggml-hexagon only
# forwards it as an ExternalProject(skel) argument, so the parent configure
# sees it undefined and CMake raises "string sub-command FIND requires 3 or 4
# parameters" 8 times. The value matters only on the QURT branch, so any
# non-empty default is enough for the Android host configure
# (measured 2026-11-24, docs/11-llm-serving-app/evidence/npu/build-hexagon.md E4/E5).
if (ONDEVICE_HEXAGON AND NOT DEFINED PREBUILT_LIB_DIR)
    set(PREBUILT_LIB_DIR "toolv21_v73" CACHE STRING "hexagon_fun.cmake include-time stub" FORCE)
endif()

# htp/CMakeLists.txt (Hexagon skel) requires CMake >= 3.22.2, but the CMake that
# AGP ships (C:/Android/cmake/3.22.1) is older and ExternalProject_Add defaults
# to ${CMAKE_COMMAND}. Point only that variable at a newer cmake found on PATH
# (measured 2026-11-24: build-hexagon.md E9).
if (ONDEVICE_HEXAGON)
    find_program(ONDEVICE_HOST_CMAKE NAMES cmake)
    if (ONDEVICE_HOST_CMAKE)
        execute_process(COMMAND "${ONDEVICE_HOST_CMAKE}" --version
                        OUTPUT_VARIABLE ONDEVICE_HOST_CMAKE_VERSION_TEXT
                        OUTPUT_STRIP_TRAILING_WHITESPACE
                        ERROR_QUIET)
        string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" ONDEVICE_HOST_CMAKE_VERSION "${ONDEVICE_HOST_CMAKE_VERSION_TEXT}")
        if (ONDEVICE_HOST_CMAKE_VERSION VERSION_GREATER_EQUAL "3.22.2")
            set(CMAKE_COMMAND "${ONDEVICE_HOST_CMAKE}")
            message(STATUS "ondevice_llm: ExternalProject cmake = ${CMAKE_COMMAND} (${ONDEVICE_HOST_CMAKE_VERSION})")
        else()
            message(WARNING "ondevice_llm: ${ONDEVICE_HOST_CMAKE} is ${ONDEVICE_HOST_CMAKE_VERSION}; Hexagon skels need CMake >= 3.22.2")
        endif()
    endif()
endif()

# C1: compile the ggml CPU backend for armv8.6-a with i8mm + dotprod + fp16.
# GGML_CPU_ARM_ARCH (declared at ggml/CMakeLists.txt:184) is turned into
# -march=<value> by ggml/src/ggml-cpu/CMakeLists.txt:210-211 on the CPU target.
# That branch runs because GGML_NATIVE is OFF (set above); GGML_CPU_ALL_VARIANTS
# stays OFF so the two cannot conflict (ggml/src/CMakeLists.txt:492-493).
# -march defines __ARM_FEATURE_MATMUL_INT8 / __ARM_FEATURE_DOTPROD /
# __ARM_FEATURE_FP16_VECTOR_ARITHMETIC, which arch/arm/quants.c gates its INT8
# matmul and dot-product kernels on (quants.c:305,843).
if (ANDROID_ABI STREQUAL "arm64-v8a")
    set(GGML_CPU_ARM_ARCH "armv8.6-a+i8mm+dotprod+fp16" CACHE STRING "ggml: CPU architecture for ARM" FORCE)
    message(STATUS "ondevice_llm: GGML_CPU_ARM_ARCH=${GGML_CPU_ARM_ARCH}")
endif()

add_subdirectory(llama.cpp)

add_library(ondevice_llm SHARED jni/llm_bridge.cpp)

# E-3: AGP packages only .so files that land in CMAKE_LIBRARY_OUTPUT_DIRECTORY
# (same constraint as the Hexagon skels at the bottom of this file). Copy the
# NDK libomp.so there so the treatment APK carries the OpenMP runtime. If the
# copy is skipped the .so is not in the APK and the app fails to load
# libondevice_llm.so (DT_NEEDED libomp.so).
if (ONDEVICE_E3_OPENMP AND EXISTS "${ONDEVICE_LIBOMP_SO}")
    if (CMAKE_LIBRARY_OUTPUT_DIRECTORY)
        set(ONDEVICE_LIBOMP_OUT_DIR "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")
    else()
        set(ONDEVICE_LIBOMP_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
    add_custom_target(ondevice_libomp_runtime ALL
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ONDEVICE_LIBOMP_SO}"
                "${ONDEVICE_LIBOMP_OUT_DIR}/libomp.so"
        COMMENT "ondevice_llm: copying libomp.so into the AGP native lib dir")
    add_dependencies(ondevice_llm ondevice_libomp_runtime)
endif()

if (ONDEVICE_OPENCL)
    # llm_bridge.cpp uses this to decide n_gpu_layers and to log the backend list.
    target_compile_definitions(ondevice_llm PRIVATE ONDEVICE_OPENCL_ENABLED=1)
endif()

target_link_libraries(ondevice_llm
    PRIVATE
        llama
        ggml
        android
        log)

# Hexagon HTP skels (libggml-htp-v73/75/79/81/85.so) are built by ExternalProject
# in <build>/llama.cpp/ggml/src/ggml-hexagon and are NOT installed by an Android
# Gradle build (no install step). AGP only packages the .so files that land in
# CMAKE_LIBRARY_OUTPUT_DIRECTORY, so copy them there before the :merge(.*)NativeLibs
# task runs (measured chain: obj -> merged_native_libs -> stripped_native_libs,
# docs/11-llm-serving-app/evidence/npu/integration-plan.md (b-0)).
if (ONDEVICE_HEXAGON)
    set(ONDEVICE_HTP_VERSIONS v73 v75 v79 v81 v85)
    set(ONDEVICE_HTP_SKELS "")
    set(ONDEVICE_HTP_PROJECTS "")
    foreach (v ${ONDEVICE_HTP_VERSIONS})
        list(APPEND ONDEVICE_HTP_SKELS    "${CMAKE_BINARY_DIR}/llama.cpp/ggml/src/ggml-hexagon/libggml-htp-${v}.so")
        list(APPEND ONDEVICE_HTP_PROJECTS "htp-${v}")
    endforeach()
    if (CMAKE_LIBRARY_OUTPUT_DIRECTORY)
        set(ONDEVICE_HTP_COPY_DIR "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")
    else()
        # Standalone configure (no AGP): keep the skels next to the other targets.
        set(ONDEVICE_HTP_COPY_DIR "${CMAKE_CURRENT_BINARY_DIR}")
        message(STATUS "ondevice_llm: CMAKE_LIBRARY_OUTPUT_DIRECTORY unset, HTP skels go to ${ONDEVICE_HTP_COPY_DIR}")
    endif()
    add_custom_target(ondevice_hexagon_skels ALL
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${ONDEVICE_HTP_SKELS}
                "${ONDEVICE_HTP_COPY_DIR}/"
        DEPENDS ${ONDEVICE_HTP_PROJECTS}
        COMMENT "ondevice_llm: copying Hexagon HTP skels into the AGP native lib dir")
    add_dependencies(ondevice_llm ondevice_hexagon_skels)
endif()
