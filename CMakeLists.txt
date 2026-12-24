cmake_minimum_required(VERSION 3.20)

# Is brass the build, or a piece of someone else's?
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(BRASS_IS_TOP_LEVEL ON)
else()
    set(BRASS_IS_TOP_LEVEL OFF)
endif()

if(BRASS_IS_TOP_LEVEL AND APPLE AND NOT CMAKE_OSX_ARCHITECTURES)
    # Default to host architecture on Apple Silicon (native arm64) or Intel (x86_64)
    # Users can pass -DCMAKE_OSX_ARCHITECTURES=x86_64 to test under Rosetta
endif()

project(brass VERSION 0.1.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Export compile commands for language servers
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default to Release if not specified (top-level only)
if(BRASS_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose build type: Debug Release RelWithDebInfo MinSizeRel." FORCE)
endif()

# Compiler flags and warnings
if(MSVC)
    # The VS generator's MSBuild runs projects in parallel but cl compiles a
    # project's sources one at a time unless /MP is given.
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/MP>)
    if(BRASS_IS_TOP_LEVEL)
        string(REPLACE "/EHsc" "/EHs" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        add_compile_options(
            $<$<COMPILE_LANGUAGE:CXX>:/EHs>
            $<$<COMPILE_LANGUAGE:CXX>:/W4>
            $<$<COMPILE_LANGUAGE:CXX>:/WX>
            $<$<COMPILE_LANGUAGE:CXX>:/wd4324>
            $<$<COMPILE_LANGUAGE:CXX>:/wd4100>
            $<$<COMPILE_LANGUAGE:CXX>:/wd4146>
            $<$<COMPILE_LANGUAGE:CXX>:/wd4456>
            $<$<COMPILE_LANGUAGE:CXX>:/wd4457>
            $<$<COMPILE_LANGUAGE:CXX>:/wd4505>
            $<$<COMPILE_LANGUAGE:CXX>:/permissive->
            $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>
            $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2>
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/Oy->
        )
    endif()
else()
    if(BRASS_IS_TOP_LEVEL)
        add_compile_options(
            -Wall
            -Wextra
            -Wpedantic
            -Wconversion
            -Wno-unused-parameter
            $<$<CONFIG:Release>:-O3>
        )
        if(WIN32 OR MINGW)
            add_link_options(-static -static-libgcc -static-libstdc++)
        elseif(NOT APPLE)
            add_link_options(-static-libgcc -static-libstdc++)
        endif()
    endif()
endif()

# Does brass emit machine code for the target this build is for?
#
# Brass supports native machine code generation for x86_64 and AArch64.
# BRASS_HOST_BACKEND is a CACHE INTERNAL so it is visible from any directory
# of a build that add_subdirectory()s brass, however deep (an app -> its JS engine -> brass),
# and the macro of the same name is on the target so C++ can ask too.
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    set(_brass_target_arch "${CMAKE_OSX_ARCHITECTURES}")
else()
    set(_brass_target_arch "${CMAKE_SYSTEM_PROCESSOR}")
endif()
if(_brass_target_arch MATCHES "^(x86_64|AMD64|amd64|x64|aarch64|arm64|ARM64)$")
    set(_brass_host_backend ON)
else()
    set(_brass_host_backend OFF)
endif()
set(BRASS_HOST_BACKEND ${_brass_host_backend} CACHE INTERNAL
    "brass emits machine code for this build's target architecture")
if(NOT BRASS_HOST_BACKEND)
    message(STATUS "brass: no code generator for ${_brass_target_arch}; "
        "JIT-executing paths are compiled but cannot run on this target")
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)

# brass library include directory
set(BRASS_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)

option(BRASS_BUILD_DOMAIN_BUILDERS
    "Build front-end domain MIR builders (audio/grammar/image/sdf/trace/ml_fusion)" ON)
option(BRASS_BUILD_FUZZ
    "Build differential fuzzer library (src/fuzz)" ${BRASS_IS_TOP_LEVEL})
option(BRASS_BUILD_SHARED "Build brass shared library" ${BRASS_IS_TOP_LEVEL})
option(BRASS_BUILD_TOOLS "Build brass CLI tools" ${BRASS_IS_TOP_LEVEL})
option(BRASS_BUILD_TESTS "Build brass tests" ${BRASS_IS_TOP_LEVEL})
option(BRASS_INSTALL "Generate CMake install rules for brass" ${BRASS_IS_TOP_LEVEL})

set(_brass_domain_builder_regex
    "/(src|include/brass)/codegen/(audio_builder|grammar_builder|image_builder|sdf_builder|trace_builder|ml_fusion)")

# brass core library
file(GLOB_RECURSE BRASS_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
)
list(APPEND BRASS_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/object/macho_writer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/target/macho_dylib_writer.cpp"
)
list(REMOVE_DUPLICATES BRASS_SOURCES)
if(NOT BRASS_BUILD_DOMAIN_BUILDERS)
    list(FILTER BRASS_SOURCES EXCLUDE REGEX "${_brass_domain_builder_regex}")
endif()
if(NOT BRASS_BUILD_FUZZ AND NOT BRASS_BUILD_TESTS AND NOT BRASS_BUILD_TOOLS)
    list(FILTER BRASS_SOURCES EXCLUDE REGEX "/src/fuzz/")
endif()

# SPIR-V compute target (src/target/spirv*, docs/spirv_backend_design.md):
# needs the Khronos SPIR-V headers (spirv/unified1/spirv.hpp,
# GLSL.std.450.h). brass vendors them in third_party/spirv-headers (MIT), so
# the target is built everywhere; -DBRASS_SPIRV_HEADERS_DIR=<dir> points the
# build at another copy (a Vulkan SDK, a SPIRV-Headers checkout). Only a
# directory without spirv/unified1/spirv.hpp leaves the target out
# (BRASS_WITH_SPIRV 0).
set(BRASS_SPIRV_HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/spirv-headers/include"
    CACHE PATH "Directory holding spirv/unified1/spirv.hpp (default: the vendored copy)")
if(BRASS_SPIRV_HEADERS_DIR AND EXISTS "${BRASS_SPIRV_HEADERS_DIR}/spirv/unified1/spirv.hpp")
    set(_brass_with_spirv ON)
else()
    set(_brass_with_spirv OFF)
    list(FILTER BRASS_SOURCES EXCLUDE REGEX "/src/target/spirv(/|_target\\.cpp$)")
    message(STATUS "brass: SPIR-V headers not found; the SPIR-V target is not built "
        "(set BRASS_SPIRV_HEADERS_DIR to the directory holding spirv/unified1/spirv.hpp)")
endif()
set(BRASS_WITH_SPIRV ${_brass_with_spirv} CACHE INTERNAL "brass builds the SPIR-V compute target")

# The entry, throw and invoke stubs of an MSVC build (cl or clang-cl) are
# assembly; GCC/Clang builds define them as file-scope asm in C++.
if(MSVC)
    if(CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^(ARM64|arm64)$")
        enable_language(ASM_MARMASM)
        list(APPEND BRASS_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/gc/gc_msvc_arm64.asm")
    else()
        enable_language(ASM_MASM)
        list(APPEND BRASS_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/gc/gc_msvc_x64.asm")
    endif()
endif()

# brass::codegen_fingerprint() (include/brass/brass.hpp): a hash of every
# file brass is built from, recomputed at build time whenever one changes
# (cmake/brass_codegen_fingerprint.cmake). The artifact cache keys on it.
file(GLOB_RECURSE _brass_fingerprint_inputs CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/*"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/*")
list(FILTER _brass_fingerprint_inputs EXCLUDE REGEX "${_brass_domain_builder_regex}")
set(_brass_fingerprint_cpp "${CMAKE_CURRENT_BINARY_DIR}/generated/brass_codegen_fingerprint.cpp")
add_custom_command(
    OUTPUT "${_brass_fingerprint_cpp}"
    COMMAND "${CMAKE_COMMAND}" "-DBRASS_ROOT=${CMAKE_CURRENT_SOURCE_DIR}" "-DOUT=${_brass_fingerprint_cpp}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/brass_codegen_fingerprint.cmake"
    DEPENDS ${_brass_fingerprint_inputs} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/brass_codegen_fingerprint.cmake"
    COMMENT "Fingerprinting brass's sources"
    VERBATIM)
list(APPEND BRASS_SOURCES "${_brass_fingerprint_cpp}")

add_library(brass STATIC ${BRASS_SOURCES})
add_library(brass::brass ALIAS brass)

# brass::fast_new: operator new and delete from blocks kept per thread
# (fast_new/fast_new.cpp says how; Windows only, nothing elsewhere). Compiled
# into each program and shared library that links it, a static library's users
# among them, and replaces that module's operators.
add_library(brass_fast_new INTERFACE)
add_library(brass::fast_new ALIAS brass_fast_new)
if(WIN32)
    target_sources(brass_fast_new INTERFACE
        "$<$<IN_LIST:$<TARGET_PROPERTY:TYPE>,EXECUTABLE;SHARED_LIBRARY;MODULE_LIBRARY>:${CMAKE_CURRENT_SOURCE_DIR}/fast_new/fast_new.cpp>")
endif()

# brass_bind_eh_symbols(<target>): an executable that links AOT objects and
# brass itself, with no runtime image exporting the canonical throw,
# personality and coroutine-frame names (include/brass/runtime/exception.hpp,
# coroutine.hpp), binds those names to brass's brass_default_* definitions.
function(brass_bind_eh_symbols target)
    set(_names brass_throw brass_rethrow brass_coro_create)
    if(WIN32)
        list(APPEND _names brass_seh_personality)
    else()
        list(APPEND _names brass_sysv_personality)
    endif()
    foreach(_name IN LISTS _names)
        string(REGEX REPLACE "^brass_" "brass_default_" _internal "${_name}")
        if(MSVC)
            target_link_options(${target} PRIVATE "/ALTERNATENAME:${_name}=${_internal}")
        elseif(APPLE)
            target_link_options(${target} PRIVATE "LINKER:-alias,_${_internal},_${_name}")
        else()
            target_link_options(${target} PRIVATE "LINKER:--defsym=${_name}=${_internal}")
        endif()
    endforeach()
endfunction()

target_include_directories(brass
    PUBLIC
        $<BUILD_INTERFACE:${BRASS_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_features(brass PUBLIC cxx_std_20)
target_compile_definitions(brass PUBLIC BRASS_HOST_BACKEND=$<BOOL:${BRASS_HOST_BACKEND}>)
target_compile_definitions(brass PUBLIC BRASS_WITH_SPIRV=$<BOOL:${BRASS_WITH_SPIRV}>)
target_link_libraries(brass PUBLIC Threads::Threads)
if(UNIX)
    target_link_libraries(brass PUBLIC ${CMAKE_DL_LIBS} m)
endif()
if(BRASS_WITH_SPIRV)
    target_include_directories(brass PUBLIC
        $<BUILD_INTERFACE:${BRASS_SPIRV_HEADERS_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/brass_third_party>)
endif()

# The Vulkan runtime (src/gpu/vulkan_driver*.cpp) loads libvulkan at run time
# but compiles against <vulkan/vulkan.h>; without the header it is built as a
# stub that reports no device, and every SPIR-V dispatch fails. The header is
# in the Vulkan SDK ($VULKAN_SDK: Windows, macOS) or on the system include
# path (Linux packages), so it is looked up here rather than left to whatever
# the compiler's environment happens to search.
find_path(BRASS_VULKAN_INCLUDE_DIR vulkan/vulkan.h
    HINTS "$ENV{VULKAN_SDK}/include" "$ENV{VULKAN_SDK}/Include"
    DOC "Directory holding vulkan/vulkan.h (without it the Vulkan runtime is a stub)")
if(BRASS_VULKAN_INCLUDE_DIR)
    target_include_directories(brass PRIVATE ${BRASS_VULKAN_INCLUDE_DIR})
else()
    message(STATUS "brass: vulkan/vulkan.h not found; the Vulkan runtime is built as a stub "
        "(install the Vulkan SDK or set BRASS_VULKAN_INCLUDE_DIR)")
endif()

if(MSVC)
    target_compile_options(brass PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/EHs>
        $<$<COMPILE_LANGUAGE:CXX>:/W4>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4324>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4100>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4146>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4456>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4457>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4505>
        $<$<COMPILE_LANGUAGE:CXX>:/permissive->
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
    )
else()
    target_compile_options(brass PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Wno-unused-parameter
    )
endif()

if(BRASS_BUILD_SHARED)
    # brass shared library (libbrass)
    add_library(brass_shared SHARED ${BRASS_SOURCES})
    add_library(brass::shared ALIAS brass_shared)

    target_include_directories(brass_shared
        PUBLIC
            $<BUILD_INTERFACE:${BRASS_INCLUDE_DIR}>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    target_compile_features(brass_shared PUBLIC cxx_std_20)
    target_compile_definitions(brass_shared PUBLIC BRASS_HOST_BACKEND=$<BOOL:${BRASS_HOST_BACKEND}>)
    target_compile_definitions(brass_shared PUBLIC BRASS_WITH_SPIRV=$<BOOL:${BRASS_WITH_SPIRV}>)
    target_compile_definitions(brass_shared INTERFACE BRASS_SHARED)
    target_link_libraries(brass_shared PRIVATE Threads::Threads)
    if(UNIX)
        target_link_libraries(brass_shared PRIVATE ${CMAKE_DL_LIBS} m)
    endif()
    if(BRASS_WITH_SPIRV)
        target_include_directories(brass_shared PUBLIC
            $<BUILD_INTERFACE:${BRASS_SPIRV_HEADERS_DIR}>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/brass_third_party>)
    endif()
    if(BRASS_VULKAN_INCLUDE_DIR)
        target_include_directories(brass_shared PRIVATE ${BRASS_VULKAN_INCLUDE_DIR})
    endif()

    target_compile_definitions(brass_shared
        PRIVATE
            BRASS_BUILD_SHARED
            BRASS_EXPORTS
    )

    set_target_properties(brass_shared PROPERTIES
        OUTPUT_NAME "brass"
        ARCHIVE_OUTPUT_NAME "brass_shared"
        EXPORT_NAME shared
        MACOSX_RPATH ON
        SOVERSION ${PROJECT_VERSION_MAJOR}
        VERSION ${PROJECT_VERSION}
    )
endif()

# Tools
if(BRASS_BUILD_TOOLS)
    add_subdirectory(tools)
endif()

# Installation
if(BRASS_INSTALL)
    install(TARGETS brass
        EXPORT brassTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    if(BRASS_BUILD_SHARED)
        install(TARGETS brass_shared
            EXPORT brassTargets
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        )
    endif()
    install(DIRECTORY "${BRASS_INCLUDE_DIR}/brass"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
    if(BRASS_WITH_SPIRV)
        install(DIRECTORY "${BRASS_SPIRV_HEADERS_DIR}/spirv"
            DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/brass_third_party")
    endif()

    install(EXPORT brassTargets
        FILE brassTargets.cmake
        NAMESPACE brass::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/brass")

    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/brassConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/brassConfig.cmake"
        INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/brass")

    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/brassConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion)

    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/brassConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/brassConfigVersion.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/brass")

    if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
        set(BRASS_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
        set(BRASS_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
    else()
        # Any absolute root works for the relative walk ("/" is not one on Windows).
        set(_brass_pc_root "${PROJECT_BINARY_DIR}/pc-root")
        file(RELATIVE_PATH _brass_pc_rel "${_brass_pc_root}/${CMAKE_INSTALL_LIBDIR}/pkgconfig" "${_brass_pc_root}")
        string(REGEX REPLACE "/$" "" _brass_pc_rel "${_brass_pc_rel}")
        set(BRASS_PC_PREFIX "\${pcfiledir}/${_brass_pc_rel}")
        set(BRASS_PC_LIBDIR "\${prefix}/${CMAKE_INSTALL_LIBDIR}")
    endif()
    if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
        set(BRASS_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
    else()
        set(BRASS_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
    endif()
    set(BRASS_PC_CFLAGS "")
    if(BRASS_WITH_SPIRV)
        set(BRASS_PC_CFLAGS " -I\${includedir}/brass_third_party")
    endif()
    if(BRASS_BUILD_SHARED AND WIN32)
        string(APPEND BRASS_PC_CFLAGS " -DBRASS_SHARED")
    endif()
    set(BRASS_PC_LIBS_PRIVATE "")
    if(APPLE)
        set(BRASS_PC_LIBS_PRIVATE "-lpthread -lc++")
    elseif(UNIX)
        set(BRASS_PC_LIBS_PRIVATE "-lpthread -ldl -lm -lstdc++")
    endif()
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/brass.pc.in"
        "${CMAKE_CURRENT_BINARY_DIR}/brass.pc"
        @ONLY)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/brass.pc"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
endif()

# Testing
if(BRASS_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
