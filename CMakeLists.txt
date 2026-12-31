cmake_minimum_required(VERSION 3.20)

# The router is a plain host program: it needs neither SYCL nor oneDNN.  This
# option builds ONLY it, with the system compiler, so its container image does
# not need the oneAPI toolchain at all (and the build does not pay for the
# device pass).  See docs/design/16-router.md §11.
option(SI_ROUTER_ONLY "build only the router (no SYCL, no oneDNN, no GPU)" OFF)

# The compiler must be selected BEFORE project(): project() enables the CXX
# language and locks in whatever compiler is current.  This used to run after
# project(), so a fresh tree configured with the system g++ and then failed on
# its first -fsycl flag; only a build directory that already had icpx cached
# worked.
if(NOT SI_ROUTER_ONLY)
    find_program(ICXX NAMES icpx PATHS /opt/intel/oneapi/compiler/latest/bin ENV PATH)
    if(NOT ICXX)
        message(FATAL_ERROR "icpx not found")
    endif()
    set(CMAKE_CXX_COMPILER ${ICXX} CACHE FILEPATH "oneAPI DPC++ compiler" FORCE)
endif()

project(sycl-infer LANGUAGES CXX)

# Server build marker for response system_fingerprint (b<build>-<revision>).
# Giraffe's prompt-processing-speed check requires a consistent self-reported
# revision marker; keep it scoped to server.cpp so device sources are unaffected.
execute_process(COMMAND git rev-parse --short=12 HEAD
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
                OUTPUT_VARIABLE SI_GIT_REV OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT SI_GIT_REV MATCHES "^[0-9a-f]+$")
    set(SI_GIT_REV "0000001")
endif()
set_source_files_properties(src/server/server.cpp
                            PROPERTIES COMPILE_DEFINITIONS "SI_SERVER_GIT_REV=\"${SI_GIT_REV}\"")

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# libsycl_infer links the engine core into a shared object, so every core
# translation unit must be PIC (the CLI pays a negligible cost for it).
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
include(CTest) # opt-in model/GPU registrations below; default ctest stays hermetic

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
add_compile_options(-Wall -Wextra -Wno-unused-parameter)

# The SYCL device images are JIT-compiled by IGC at run time.  A Debug build
# (icpx defaults to -O0, which DPC++ forwards to the device backend as
# -cl-opt-disable) makes the kernels.cpp device image ~20x larger and its IGC
# translation take minutes: every GPU workload then looks like a hang.  Keep
# device code optimized even when the host build is Debug.
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    add_compile_options(-O2)
endif()

if(NOT SI_ROUTER_ONLY)
    add_compile_options(-fsycl)
    add_link_options(-fsycl)
endif()

option(SYCL_INFER_AOT "AOT compile for the target GPU (avoids runtime JIT)" OFF)
# The ocloc target is device-specific and must agree with the device profile the
# binary will select at runtime (src/device/device_profile.h), so it is a BUILD-side
# mirror of a profile value.  The default stays `adl-p` because the primary dev
# box is the Iris Xe; the 2x A770 host must pass -DSYCL_INFER_AOT_DEVICE=acm-g10.
# Check `ocloc query` for any other SKU rather than inheriting either default.
set(SYCL_INFER_AOT_DEVICE "adl-p" CACHE STRING "ocloc target device for SYCL_INFER_AOT (adl-p = Iris Xe, acm-g10 = A770/DG2, lnl = Arc 140V / Xe2 Lunar Lake, bmg = Battlemage)")
set(SYCL_INFER_AOT_PROFILE "" CACHE STRING "device profile key baked into the binary; empty = auto-detect from the SYCL device name")
# The AOT device-target flags live on an INTERFACE library, not on the whole
# directory.  The router is compiled with -fno-sycl, and icpx rejects
# -fsycl-targets unless -fsycl is also in effect - -fno-sycl does not cancel
# it, so a directory-wide flag breaks every router target.  Linking this
# interface (PUBLIC from the two libraries that carry device images) puts the
# flags on the compile of each SYCL consumer and on its final, ocloc-driven
# link, and nowhere else.
add_library(si_aot_flags INTERFACE)
if(SYCL_INFER_AOT AND NOT SI_ROUTER_ONLY)
    target_compile_options(si_aot_flags INTERFACE -fsycl-targets=spir64_gen -Xs "-device ${SYCL_INFER_AOT_DEVICE}")
    target_link_options(si_aot_flags INTERFACE -fsycl-targets=spir64_gen -Xs "-device ${SYCL_INFER_AOT_DEVICE}")
    if(SYCL_INFER_AOT_PROFILE)
        # bake the profile in, so an AOT binary built for one card says so even
        # when it runs somewhere the name would mislead
        add_compile_definitions(SI_FORCE_DEVICE_PROFILE="${SYCL_INFER_AOT_PROFILE}")
        message(STATUS "sycl-infer: device profile baked in: ${SYCL_INFER_AOT_PROFILE}")
    endif()
    # AOT lowering (llvm-foreach -> ocloc/IGC) runs once per device image at the
    # final link and costs minutes of IGC work per image.  The default code split
    # (`auto`) merges a whole module into one image, which serialises that work;
    # `per_kernel` emits one image per kernel so they can be lowered in parallel
    # (and skipped individually if the ocloc cache is usable).
    target_link_options(si_aot_flags INTERFACE -fsycl-device-code-split=per_kernel)
    # The post-link device step defaults to a single ocloc process even on a
    # many-core host; this is what makes an AOT build look serial.  Each job is a
    # separate IGC translation, so RAM use scales with the count.
    set(SYCL_INFER_AOT_JOBS "" CACHE STRING
        "Parallel ocloc/IGC jobs for the SYCL_INFER_AOT device-link step (default: nproc)")
    if(NOT SYCL_INFER_AOT_JOBS)
        include(ProcessorCount)
        ProcessorCount(SYCL_INFER_AOT_JOBS)
    endif()
    if(SYCL_INFER_AOT_JOBS LESS 1)
        set(SYCL_INFER_AOT_JOBS 1)
    endif()
    target_link_options(si_aot_flags INTERFACE -fsycl-max-parallel-link-jobs=${SYCL_INFER_AOT_JOBS})
    # NOTE: `-g` (a Debug build) makes each device image several times larger and
    # slower to lower; configure with `-DCMAKE_BUILD_TYPE=Release` for AOT.
endif()

# Xe2-only kernels.  The tiled prefill expert GEMM has a 75,264 B-SLM wide tile
# (BM=64 x BN=512) that only lowers for an Xe2 target; a 64 KB device image
# (adl-p / acm-g10) must not contain it, or ocloc fails at the final link.  A
# JIT build keeps it (the runtime default is the queue card's profile
# moe.tiled_wide, with PF_MOE_TILED_WIDE as the A/B, and the launcher declines
# on a card whose profile has less than 73.5 KB of SLM), and an AOT build gets
# it only when its target is Xe2 (`lnl` Lunar Lake, `bmg` Battlemage).
if(NOT SI_ROUTER_ONLY)
    set(SI_XE2_TARGET OFF)
    if(NOT SYCL_INFER_AOT)
        set(SI_XE2_TARGET ON)
    elseif(SYCL_INFER_AOT_DEVICE MATCHES "^(lnl|bmg|acm-g1[12])")
        set(SI_XE2_TARGET ON)
    endif()
    if(SI_XE2_TARGET)
        add_compile_definitions(SI_MOE_TILED_WIDE=1)
        message(STATUS "sycl-infer: Xe2 wide device kernels enabled (SI_MOE_TILED_WIDE)")
        if(SYCL_INFER_AOT)
            # ocloc rejects a reqd_sub_group_size(8) kernel when lowering for
            # an Xe2 target (Lunar Lake/Battlemage advertise only 16 and 32),
            # and AOT lowers every instantiated kernel whether or not the
            # runtime would dispatch it.  nat_gemm's SG=8 form is therefore
            # omitted from an Xe2 AOT image; the launcher takes SG=16, which
            # is numerically identical.
            add_compile_definitions(SI_NO_SG8=1)
            message(STATUS "sycl-infer: Xe2 AOT - SG=8 kernel images omitted (SI_NO_SG8)")
        endif()
    endif()
endif()

# The DPAS/XMX kernels (moe_dpas.cpp) cannot be lowered for a card without the
# matrix unit: IGC refuses the intrinsic on Xe-LP (adl-p), and AOT lowers every
# instantiated kernel.  Keep declarations/stubs for non-DPAS AOT targets; a JIT
# build keeps the kernels and the runtime has_dpas_for_queue() guard prevents
# their first lowering on an unsupported card.  Known DPAS ocloc targets are
# Xe-HPG DG2 (acm-g10/g11/g12) and Xe2 (lnl Lunar Lake, bmg Battlemage).
if(SYCL_INFER_AOT AND NOT SYCL_INFER_AOT_DEVICE MATCHES "^(acm-g1[012]|lnl|bmg)")
    add_compile_definitions(SI_NO_DPAS=1)
    message(STATUS "sycl-infer: AOT non-DPAS target - DPAS kernels stubbed (SI_NO_DPAS)")
endif()

# ---------------------------------------------------------------- core library
# Everything from here to the router section needs SYCL; SI_ROUTER_ONLY skips
# it (the router links none of it).
if(NOT SI_ROUTER_ONLY)

# A770 grouped-u4 expert gate/up: lower the OpenCL C 256-GRF kernel at build
# time with ocloc (intel-ocloc in the build image) and embed the native zebin.
# The runtime only loads the embedded bytes through Level Zero in the SYCL
# queue's native context; no runtime ocloc/OpenCL is needed.  Missing ocloc or
# Level Zero stubs the module cleanly (PF_Q4_DPAS_OCL always falls back).
set(DPAS_OCL_SRC "${CMAKE_SOURCE_DIR}/src/backend/gpu/kernels/moe_dpas_ocl.cl")
set(DPAS_OCL_EMBED "${CMAKE_SOURCE_DIR}/src/backend/gpu/kernels/embed_zebin.cmake")
set(DPAS_OCL_HEADERS "")
find_program(OCLOC_EXECUTABLE NAMES ocloc)
set(DPAS_OCL_NAMES mt2 mt4 cb4_mt2 cb4_mt4 u4_fuse cb4_fuse cb4_fuse_nooff dn_i8 dn_u4)
foreach(v IN ITEMS ${DPAS_OCL_NAMES})
    set(DPAS_OCL_FUSE 0)
    set(DPAS_OCL_WITH_OFF 1)
    set(DPAS_OCL_PREUNPACK 0)
    set(DPAS_OCL_DIRECT_PAIR 0)
    set(DPAS_OCL_CB4 0)
    set(DPAS_OCL_MT 4)
    set(DPAS_OCL_PIPE 0)
    if(v STREQUAL "mt2")
        set(DPAS_OCL_CB4 0)
        set(DPAS_OCL_MT 2)
        set(DPAS_OCL_PIPE 1)
    elseif(v STREQUAL "mt4")
        set(DPAS_OCL_CB4 0)
        set(DPAS_OCL_MT 4)
        set(DPAS_OCL_PIPE 0)
    elseif(v STREQUAL "cb4_mt2")
        set(DPAS_OCL_CB4 1)
        set(DPAS_OCL_MT 2)
        set(DPAS_OCL_PIPE 1)
    elseif(v STREQUAL "u4_fuse")
        set(DPAS_OCL_CB4 0)
        set(DPAS_OCL_MT 4)
        set(DPAS_OCL_PIPE 0)
        set(DPAS_OCL_FUSE 1)
    elseif(v STREQUAL "cb4_fuse")
        set(DPAS_OCL_CB4 1)
        set(DPAS_OCL_MT 4)
        set(DPAS_OCL_PIPE 0)
        set(DPAS_OCL_FUSE 1)
    elseif(v STREQUAL "cb4_fuse_nooff")
        # IQ4_XS/IQ4_NL keep their signed codebook values in the index plane,
        # so their f16 offset plane is all zero; skip loading it and the
        # offset mad in the epilogue.
        set(DPAS_OCL_CB4 1)
        set(DPAS_OCL_WITH_OFF 0)
        set(DPAS_OCL_MT 4)
        set(DPAS_OCL_PIPE 0)
        set(DPAS_OCL_FUSE 1)
    elseif(v STREQUAL "dn_i8")
        set(DPAS_OCL_CB4 0)
        set(DPAS_OCL_MT 4)
        set(DPAS_OCL_PIPE 0)
        set(DPAS_OCL_WITH_OFF 0)
        set(DPAS_OCL_PREUNPACK 1)
        set(DPAS_OCL_DIRECT_PAIR 1)
    elseif(v STREQUAL "dn_u4")
        set(DPAS_OCL_CB4 0)
        set(DPAS_OCL_MT 4)
        set(DPAS_OCL_PIPE 0)
        set(DPAS_OCL_WITH_OFF 1)
        set(DPAS_OCL_PREUNPACK 0)
        set(DPAS_OCL_DIRECT_PAIR 1)
    else()
        set(DPAS_OCL_CB4 1)
        set(DPAS_OCL_MT 4)
        set(DPAS_OCL_PIPE 0)
    endif()
    set(DPAS_OCL_HDR "${CMAKE_CURRENT_BINARY_DIR}/moe_dpas_ocl_zebin_${v}.h")
    list(APPEND DPAS_OCL_HEADERS "${DPAS_OCL_HDR}")
    if(OCLOC_EXECUTABLE AND EXISTS "${DPAS_OCL_SRC}")
        set(DPAS_OCL_DIR "${CMAKE_CURRENT_BINARY_DIR}/moe_dpas_ocl_bin_${v}")
        add_custom_command(OUTPUT "${DPAS_OCL_HDR}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${DPAS_OCL_DIR}"
            COMMAND "${OCLOC_EXECUTABLE}" compile -file "${DPAS_OCL_SRC}" -device acm-g10
                    -options "-cl-intel-256-GRF-per-thread -cl-mad-enable -DMT=${DPAS_OCL_MT} -DNT=4 -DWITH_OFF=${DPAS_OCL_WITH_OFF} -DPREUNPACK=${DPAS_OCL_PREUNPACK} -DCORE_ONLY=0 -DPIPE=${DPAS_OCL_PIPE} -DIOUTER=1 -DPIPE_SCALE_PREFETCH=1 -DSPLITEPI=0 -DCB4=${DPAS_OCL_CB4} -DFUSE_GU=${DPAS_OCL_FUSE} -DDIRECT_PAIR=${DPAS_OCL_DIRECT_PAIR}"
                    -out_dir "${DPAS_OCL_DIR}"
            COMMAND ${CMAKE_COMMAND} "-DIN=${DPAS_OCL_DIR}/moe_dpas_ocl_dg2.bin"
                    "-DOUT=${DPAS_OCL_HDR}" "-DNS=moe_dpas_ocl_zebin_${v}" "-P" "${DPAS_OCL_EMBED}"
            DEPENDS "${DPAS_OCL_SRC}" "${DPAS_OCL_EMBED}"
            VERBATIM)
    else()
        file(WRITE "${DPAS_OCL_HDR}"
            "#pragma once\n#include <cstddef>\nnamespace si { namespace moe_dpas_ocl_zebin_${v} { static const unsigned char kZebin[] = {0}; static const size_t kZebinSize = 0; } }\n")
    endif()
endforeach()
# Raw Q5_K/Q6_K routed-expert DPAS variants (same ocloc/embed path): q5 gate/up
# and down (MT2 cold/MT4 hot) and q6 down (MT2/MT4).
set(DPAS_RAW_OCL_SRC "${CMAKE_SOURCE_DIR}/src/backend/gpu/kernels/moe_dpas_raw_ocl.cl")
set(DPAS_RAW_OCL_NAMES q5_mt2 q5_mt8 q6_mt2 q6_mt8 q5_fuse q5_mt4 q5_fuse_mt4)
foreach(v IN ITEMS ${DPAS_RAW_OCL_NAMES})
    set(DPAS_RAW_FLAGS "")
    if(v STREQUAL "q5_mt2")
        set(DPAS_RAW_QTYPE 5)
        set(DPAS_RAW_MT 2)
        set(DPAS_RAW_NT 4)
    elseif(v STREQUAL "q5_mt8")
        set(DPAS_RAW_QTYPE 5)
        set(DPAS_RAW_MT 8)
        set(DPAS_RAW_NT 2)
        set(DPAS_RAW_FLAGS "-DNXI_MAJOR=1")
    elseif(v STREQUAL "q6_mt2")
        set(DPAS_RAW_QTYPE 6)
        set(DPAS_RAW_MT 2)
        set(DPAS_RAW_NT 2)
    elseif(v STREQUAL "q5_fuse")
        set(DPAS_RAW_QTYPE 5)
        set(DPAS_RAW_MT 8)
        set(DPAS_RAW_NT 2)
        set(DPAS_RAW_FLAGS "-DFUSE_GU=1")
    elseif(v STREQUAL "q5_mt4")
        set(DPAS_RAW_QTYPE 5)
        set(DPAS_RAW_MT 4)
        set(DPAS_RAW_NT 2)
        set(DPAS_RAW_FLAGS "-DNXI_MAJOR=1")
    elseif(v STREQUAL "q5_fuse_mt4")
        set(DPAS_RAW_QTYPE 5)
        set(DPAS_RAW_MT 4)
        set(DPAS_RAW_NT 2)
        set(DPAS_RAW_FLAGS "-DFUSE_GU=1")
    else()
        set(DPAS_RAW_QTYPE 6)
        set(DPAS_RAW_MT 8)
        set(DPAS_RAW_NT 2)
        set(DPAS_RAW_FLAGS "-DNOROWP=1")
    endif()
    set(DPAS_RAW_OCL_HDR "${CMAKE_CURRENT_BINARY_DIR}/moe_dpas_raw_ocl_zebin_${v}.h")
    list(APPEND DPAS_OCL_HEADERS "${DPAS_RAW_OCL_HDR}")
    if(OCLOC_EXECUTABLE AND EXISTS "${DPAS_RAW_OCL_SRC}")
        set(DPAS_RAW_OCL_DIR "${CMAKE_CURRENT_BINARY_DIR}/moe_dpas_raw_ocl_bin_${v}")
        add_custom_command(OUTPUT "${DPAS_RAW_OCL_HDR}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${DPAS_RAW_OCL_DIR}"
            COMMAND "${OCLOC_EXECUTABLE}" compile -file "${DPAS_RAW_OCL_SRC}" -device acm-g10
                    -options "-cl-intel-256-GRF-per-thread -cl-mad-enable -DMT=${DPAS_RAW_MT} -DNT=${DPAS_RAW_NT} -DQTYPE=${DPAS_RAW_QTYPE} ${DPAS_RAW_FLAGS}"
                    -out_dir "${DPAS_RAW_OCL_DIR}"
            COMMAND ${CMAKE_COMMAND} "-DIN=${DPAS_RAW_OCL_DIR}/moe_dpas_raw_ocl_dg2.bin"
                    "-DOUT=${DPAS_RAW_OCL_HDR}" "-DNS=moe_dpas_raw_ocl_zebin_${v}" "-P" "${DPAS_OCL_EMBED}"
            DEPENDS "${DPAS_RAW_OCL_SRC}" "${DPAS_OCL_EMBED}"
            VERBATIM)
    else()
        file(WRITE "${DPAS_RAW_OCL_HDR}"
            "#pragma once\n#include <cstddef>\nnamespace si { namespace moe_dpas_raw_ocl_zebin_${v} { static const unsigned char kZebin[] = {0}; static const size_t kZebinSize = 0; } }\n")
    endif()
endforeach()
# Native GGUF-layout Q4_K / IQ4_XS routed-expert gate/up DPAS variants
# (same ocloc/embed path): fused gate/up+SiLU output at pair rows, raw 144-byte
# Q4_K / 136-byte IQ4_XS superblocks, no u4 expansion copy.
set(DPAS_RAW4_OCL_SRC "${CMAKE_SOURCE_DIR}/src/backend/gpu/kernels/moe_dpas_raw4_ocl.cl")
set(DPAS_RAW4_OCL_NAMES
    q4_mt4nt4 q4_mt4nt2 q4_mt2nt4 q4_mt8nt2 q4_mt4nt2_g128 q4_mt2nt4_g128
    iq4_mt4nt4 iq4_mt4nt2 iq4_mt2nt4 iq4_mt8nt2 iq4_mt4nt2_g128 iq4_mt2nt4_g128)
foreach(v IN ITEMS ${DPAS_RAW4_OCL_NAMES})
    if(v MATCHES "^iq4_")
        set(DPAS_RAW4_QTYPE 23)
    else()
        set(DPAS_RAW4_QTYPE 12)
    endif()
    if(v MATCHES "mt8nt2")
        set(DPAS_RAW4_MT 8)
        set(DPAS_RAW4_NT 2)
    elseif(v MATCHES "mt4nt4")
        set(DPAS_RAW4_MT 4)
        set(DPAS_RAW4_NT 4)
    elseif(v MATCHES "mt4nt2")
        set(DPAS_RAW4_MT 4)
        set(DPAS_RAW4_NT 2)
    else()
        set(DPAS_RAW4_MT 2)
        set(DPAS_RAW4_NT 4)
    endif()
    if(v MATCHES "_g128$")
        set(DPAS_RAW4_GRF "")
    else()
        set(DPAS_RAW4_GRF "-cl-intel-256-GRF-per-thread ")
    endif()
    set(DPAS_RAW4_OCL_HDR "${CMAKE_CURRENT_BINARY_DIR}/moe_dpas_raw4_ocl_zebin_${v}.h")
    list(APPEND DPAS_OCL_HEADERS "${DPAS_RAW4_OCL_HDR}")
    if(OCLOC_EXECUTABLE AND EXISTS "${DPAS_RAW4_OCL_SRC}")
        set(DPAS_RAW4_OCL_DIR "${CMAKE_CURRENT_BINARY_DIR}/moe_dpas_raw4_ocl_bin_${v}")
        add_custom_command(OUTPUT "${DPAS_RAW4_OCL_HDR}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${DPAS_RAW4_OCL_DIR}"
            COMMAND "${OCLOC_EXECUTABLE}" compile -file "${DPAS_RAW4_OCL_SRC}" -device acm-g10
                    -options "${DPAS_RAW4_GRF}-cl-mad-enable -DMT=${DPAS_RAW4_MT} -DNT=${DPAS_RAW4_NT} -DQTYPE=${DPAS_RAW4_QTYPE} -DFUSE_GU=1"
                    -out_dir "${DPAS_RAW4_OCL_DIR}"
            COMMAND ${CMAKE_COMMAND} "-DIN=${DPAS_RAW4_OCL_DIR}/moe_dpas_raw4_ocl_dg2.bin"
                    "-DOUT=${DPAS_RAW4_OCL_HDR}" "-DNS=moe_dpas_raw4_ocl_zebin_${v}" "-P" "${DPAS_OCL_EMBED}"
            DEPENDS "${DPAS_RAW4_OCL_SRC}" "${DPAS_OCL_EMBED}"
            VERBATIM)
    else()
        file(WRITE "${DPAS_RAW4_OCL_HDR}"
            "#pragma once\n#include <cstddef>\nnamespace si { namespace moe_dpas_raw4_ocl_zebin_${v} { static const unsigned char kZebin[] = {0}; static const size_t kZebinSize = 0; } }\n")
    endif()
endforeach()
# f16 DPAS attention GEMM (QK/PV) for A770: same ocloc/embed path.
set(ATTN_DPAS_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/gpu/kernels/attn_dpas_f16.cl")
set(ATTN_DPAS_HDR "${CMAKE_CURRENT_BINARY_DIR}/attn_dpas_f16_zebin.h")
list(APPEND DPAS_OCL_HEADERS "${ATTN_DPAS_HDR}")
if(OCLOC_EXECUTABLE AND EXISTS "${ATTN_DPAS_SRC}")
    set(ATTN_DPAS_DIR "${CMAKE_CURRENT_BINARY_DIR}/attn_dpas_f16_bin")
    add_custom_command(OUTPUT "${ATTN_DPAS_HDR}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${ATTN_DPAS_DIR}"
        COMMAND "${OCLOC_EXECUTABLE}" compile -file "${ATTN_DPAS_SRC}" -device acm-g10
                -options "-cl-mad-enable -DMT=4 -DNT=2"
                -out_dir "${ATTN_DPAS_DIR}"
        COMMAND ${CMAKE_COMMAND} "-DIN=${ATTN_DPAS_DIR}/attn_dpas_f16_dg2.bin"
                "-DOUT=${ATTN_DPAS_HDR}" "-DNS=attn_dpas_f16_zebin" "-P" "${DPAS_OCL_EMBED}"
        DEPENDS "${ATTN_DPAS_SRC}" "${DPAS_OCL_EMBED}"
        VERBATIM)
else()
    file(WRITE "${ATTN_DPAS_HDR}"
        "#pragma once\n#include <cstddef>\nnamespace si { namespace attn_dpas_f16_zebin { static const unsigned char kZebin[] = {0}; static const size_t kZebinSize = 0; } }\n")
endif()

# Dense native grouped-int8 GEMM (Q8_0 native store) SG8 + SLM OpenCL kernel.
# Two modules from the same source: wide (256-GRF, all block GEMM kernels) and
# compact (128-GRF, shared decoded-B kernel only; 8 warps/EU).
set(DENSE_OCL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/gpu/kernels/dense_ocl.cl")
set(DENSE_OCL_HDR "${CMAKE_CURRENT_BINARY_DIR}/dense_ocl_zebin.h")
set(DENSE_OCL_COMPACT_HDR "${CMAKE_CURRENT_BINARY_DIR}/dense_ocl_compact_zebin.h")
set(DENSE_OCL_TAIL_HDR "${CMAKE_CURRENT_BINARY_DIR}/dense_ocl_tail_zebin.h")
list(APPEND DPAS_OCL_HEADERS "${DENSE_OCL_HDR}" "${DENSE_OCL_COMPACT_HDR}" "${DENSE_OCL_TAIL_HDR}")
if(OCLOC_EXECUTABLE AND EXISTS "${DENSE_OCL_SRC}")
    set(DENSE_OCL_DIR "${CMAKE_CURRENT_BINARY_DIR}/dense_ocl_bin")
    set(DENSE_OCL_COMPACT_DIR "${CMAKE_CURRENT_BINARY_DIR}/dense_ocl_compact_bin")
    set(DENSE_OCL_TAIL_DIR "${CMAKE_CURRENT_BINARY_DIR}/dense_ocl_tail_bin")
    add_custom_command(OUTPUT "${DENSE_OCL_HDR}" "${DENSE_OCL_COMPACT_HDR}" "${DENSE_OCL_TAIL_HDR}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${DENSE_OCL_DIR}" "${DENSE_OCL_COMPACT_DIR}" "${DENSE_OCL_TAIL_DIR}"
        COMMAND "${OCLOC_EXECUTABLE}" compile -file "${DENSE_OCL_SRC}" -device acm-g10
                -options "-cl-intel-256-GRF-per-thread -cl-mad-enable -DDENSE_WIDE"
                -out_dir "${DENSE_OCL_DIR}"
        COMMAND ${CMAKE_COMMAND} "-DIN=${DENSE_OCL_DIR}/dense_ocl_dg2.bin"
                "-DOUT=${DENSE_OCL_HDR}" "-DNS=dense_ocl_zebin" "-P" "${DPAS_OCL_EMBED}"
        COMMAND "${OCLOC_EXECUTABLE}" compile -file "${DENSE_OCL_SRC}" -device acm-g10
                -options "-cl-intel-256-GRF-per-thread -cl-mad-enable -DDENSE_WIDE -DDENSE_TAIL_GUARD"
                -out_dir "${DENSE_OCL_TAIL_DIR}"
        COMMAND ${CMAKE_COMMAND} "-DIN=${DENSE_OCL_TAIL_DIR}/dense_ocl_dg2.bin"
                "-DOUT=${DENSE_OCL_TAIL_HDR}" "-DNS=dense_ocl_tail_zebin" "-P" "${DPAS_OCL_EMBED}"
        COMMAND "${OCLOC_EXECUTABLE}" compile -file "${DENSE_OCL_SRC}" -device acm-g10
                -options "-cl-mad-enable -DDENSE_COMPACT"
                -out_dir "${DENSE_OCL_COMPACT_DIR}"
        COMMAND ${CMAKE_COMMAND} "-DIN=${DENSE_OCL_COMPACT_DIR}/dense_ocl_dg2.bin"
                "-DOUT=${DENSE_OCL_COMPACT_HDR}" "-DNS=dense_ocl_compact_zebin" "-P" "${DPAS_OCL_EMBED}"
        DEPENDS "${DENSE_OCL_SRC}" "${DPAS_OCL_EMBED}"
        VERBATIM)
else()
    file(WRITE "${DENSE_OCL_HDR}"
        "#pragma once\n#include <cstddef>\nnamespace si { namespace dense_ocl_zebin { static const unsigned char kZebin[] = {0}; static const size_t kZebinSize = 0; } }\n")
    file(WRITE "${DENSE_OCL_COMPACT_HDR}"
        "#pragma once\n#include <cstddef>\nnamespace si { namespace dense_ocl_compact_zebin { static const unsigned char kZebin[] = {0}; static const size_t kZebinSize = 0; } }\n")
    file(WRITE "${DENSE_OCL_TAIL_HDR}"
        "#pragma once\n#include <cstddef>\nnamespace si { namespace dense_ocl_tail_zebin { static const unsigned char kZebin[] = {0}; static const size_t kZebinSize = 0; } }\n")
endif()

# i4 QSA sparse direct attention (mixed s8 x i4 DPAS K tiles + scalar V):
# default 128-GRF build measured 1.8x faster than the unpack+simd i4 direct
# kernel at 16k-class prefill (3.15 vs 5.67 ms per 320-row wave, 8 splits).
set(QSA_I4_DPAS_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/gpu/kernels/qsa_i4_dpas.cl")
set(QSA_I4_DPAS_HDR "${CMAKE_CURRENT_BINARY_DIR}/qsa_i4_dpas_zebin.h")
list(APPEND DPAS_OCL_HEADERS "${QSA_I4_DPAS_HDR}")
if(OCLOC_EXECUTABLE AND EXISTS "${QSA_I4_DPAS_SRC}")
    set(QSA_I4_DPAS_DIR "${CMAKE_CURRENT_BINARY_DIR}/qsa_i4_dpas_bin")
    add_custom_command(OUTPUT "${QSA_I4_DPAS_HDR}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${QSA_I4_DPAS_DIR}"
        COMMAND "${OCLOC_EXECUTABLE}" compile -file "${QSA_I4_DPAS_SRC}" -device acm-g10
                -out_dir "${QSA_I4_DPAS_DIR}"
        COMMAND ${CMAKE_COMMAND} "-DIN=${QSA_I4_DPAS_DIR}/qsa_i4_dpas_dg2.bin"
                "-DOUT=${QSA_I4_DPAS_HDR}" "-DNS=qsa_i4_dpas_zebin" "-P" "${DPAS_OCL_EMBED}"
        DEPENDS "${QSA_I4_DPAS_SRC}" "${DPAS_OCL_EMBED}"
        VERBATIM)
else()
    file(WRITE "${QSA_I4_DPAS_HDR}"
        "#pragma once\n#include <cstddef>\nnamespace si { namespace qsa_i4_dpas_zebin { static const unsigned char kZebin[] = {0}; static const size_t kZebinSize = 0; } }\n")
endif()

add_custom_target(moe_dpas_ocl_zebin DEPENDS ${DPAS_OCL_HEADERS})

add_library(sycl_infer_core STATIC
    third_party/unicode.cpp
    third_party/unicode-data.cpp
    # device: per-GPU tuning profiles + the registry that selects one
    src/device/device_registry.cpp
    src/device/h2d_probe.cpp
    src/device/profiles/arc_a770.cpp
    src/device/profiles/iris_xe.cpp
    src/device/profiles/arc_140v.cpp
    # common: quantization formats and shared low-level helpers
    src/common/w8.cpp
    src/common/w4.cpp
    # common: host ISA detection (compiled without -fsycl, see below)
    src/common/cpu_isa.cpp
    # backend: the shared interface plus the GPU and CPU implementations
    src/backend/dnnl_gemm.cpp
    src/backend/weight_store.cpp
    src/backend/gpu/gpu_backend.cpp
    src/backend/cpu/cpu_backend.cpp
    # cpu kernels: one translation unit per host kernel (compiled without -fsycl)
    src/backend/cpu/kernels/common.cpp
    src/backend/cpu/kernels/rmsnorm.cpp
    src/backend/cpu/kernels/embed.cpp
    src/backend/cpu/kernels/copy_row.cpp
    src/backend/cpu/kernels/gemv.cpp
    src/backend/cpu/kernels/qk_norm_rope.cpp
    src/backend/cpu/kernels/attn.cpp
    src/backend/cpu/kernels/conv.cpp
    src/backend/cpu/kernels/gdn.cpp
    src/backend/cpu/kernels/gated_norm.cpp
    src/backend/cpu/kernels/xq.cpp
    src/backend/cpu/kernels/dp4a.cpp
    src/backend/cpu/kernels/i8.cpp
    src/backend/cpu/kernels/moe.cpp
    src/backend/cpu/kernels/q4exp.cpp
    src/backend/cpu/kernels/qsa.cpp
    src/backend/cpu/kernels/inkling_vision.cpp
    # gpu kernels: one translation unit per device kernel
    src/backend/gpu/kernels/kv_type.cpp
    src/backend/gpu/kernels/rmsnorm.cpp
    src/backend/gpu/kernels/embed.cpp
    src/backend/gpu/kernels/copy_row.cpp
    src/backend/gpu/kernels/gemv.cpp
    src/backend/gpu/kernels/gemv_q2_0.cpp
    src/backend/gpu/kernels/gemv_dec_vt.cpp
    src/backend/gpu/kernels/dense_gemm.cpp
    src/backend/gpu/kernels/dense_ocl.cpp
    src/backend/gpu/kernels/w4_gemv.cpp
    src/backend/gpu/kernels/qk_norm_rope.cpp
    src/backend/gpu/kernels/attn.cpp
    src/backend/gpu/kernels/qsa.cpp
    src/backend/gpu/kernels/attn_xmx.cpp
    src/backend/gpu/kernels/attn_dpas_f16.cpp
    src/backend/gpu/kernels/conv.cpp
    src/backend/gpu/kernels/gdn.cpp
    src/backend/gpu/kernels/gated_norm.cpp
    src/backend/gpu/kernels/xq.cpp
    src/backend/gpu/kernels/mtp.cpp
    src/backend/gpu/kernels/mtp_argmax.cpp
    src/backend/gpu/kernels/dflash.cpp
    src/backend/gpu/kernels/dspark.cpp
    src/backend/gpu/kernels/moe.cpp
    src/backend/gpu/kernels/moe_dpas.cpp
    src/backend/gpu/kernels/moe_dpas_ocl.cpp
    src/backend/gpu/kernels/inkling2.cpp
    src/backend/gpu/kernels/inkling2_attn.cpp
    src/backend/gpu/kernels/inkling2_moe.cpp
    src/backend/gpu/kernels/moe_tiled.cpp
    src/backend/gpu/kernels/moe_raw_gemv.cpp
    src/backend/gpu/kernels/moe_q5_dp4a.cpp
    src/backend/gpu/kernels/moe_q6_dp4a.cpp
    src/backend/gpu/kernels/moe_grp_u4.cpp
    src/backend/gpu/kernels/moe_batch.cpp
    src/backend/gpu/kernels/dp4a_common.cpp
    src/backend/gpu/kernels/dp4a_gemv.cpp
    src/backend/gpu/kernels/dp4a_gemm.cpp
    src/backend/gpu/kernels/vit.cpp
    src/backend/gpu/kernels/ds41_vision.cpp
    src/backend/gpu/kernels/inkling_vision.cpp
    src/backend/gpu/kernels/ds41_attn.cpp
    src/backend/gpu/kernels/ds41_hc.cpp
    src/backend/gpu/kernels/ds41_iq2.cpp
    src/backend/gpu/kernels/ds41_mxfp4.cpp
    src/backend/gpu/kernels/ds41_ops.cpp
    src/backend/gpu/kernels/at.cpp
    src/backend/gpu/kernels/q4exp.cpp
    src/backend/gpu/kernels/q4_verify.cpp
    src/backend/gpu/kernels/q4_ple.cpp
    src/backend/gpu/kernels/q4_mixer.cpp
    src/backend/gpu/kernels/q4_verify.cpp
    # model: GGUF loading, weights, tokenizer
    src/model/gguf.cpp
    src/model/model.cpp
    src/model/arch/registry.cpp
    src/model/arch/qwen35/load.cpp
    src/model/arch/qwen35/profile.cpp
    src/model/arch/qwen35moe/load.cpp
    src/model/arch/qwen35moe/profile.cpp
    src/model/arch/qwen4exp/load.cpp
    src/model/arch/qwen4exp/profile.cpp
    src/model/arch/qwen2vl/load.cpp
    src/model/arch/qwen2vl/profile.cpp
    src/model/arch/deepseek41/load.cpp
    src/model/arch/deepseek41/profile.cpp
    src/model/arch/deepseek41/draft_plan.cpp
    src/model/arch/deepseek41/draft_model.cpp
    src/model/arch/inkling2/load.cpp
    src/model/arch/inkling2/profile.cpp
    src/model/dflash.cpp
    src/model/tokenizer.cpp
    # mm: multimodal image/video/audio preprocessing + vision/audio encoders
    src/mm/image.cpp
    src/mm/video.cpp
    src/mm/audio.cpp
    src/mm/vision.cpp
    src/mm/audio_model.cpp
    src/mm/multimodal.cpp
    # engine: forward execution, graph capture, KV pool, prefix cache
    src/engine/engine.cpp
    src/engine/graph.cpp
    src/engine/engram_cache.cpp
    src/engine/score.cpp
    src/engine/spec/mtp.cpp
    src/engine/spec/dflash.cpp
    src/engine/arch/qwen4exp/forward.cpp
    src/engine/arch/qwen4exp/expert.cpp
    src/engine/arch/qwen4exp/bank.cpp
    src/engine/arch/qwen4exp/ple.cpp
    src/engine/arch/qwen4exp/qsa.cpp
    src/engine/arch/qwen4exp/runtime.cpp
    src/engine/arch/qwen4exp/mtp.cpp
    src/engine/arch/deepseek41/forward_host.cpp
    src/engine/arch/deepseek41/forward_gpu.cpp
    src/engine/arch/deepseek41/dense_store.cpp
    src/engine/arch/deepseek41/engram_cache.cpp
    src/engine/arch/deepseek41/runtime.cpp
    src/engine/arch/inkling2/runtime.cpp
    src/engine/arch/inkling2/forward_host.cpp
    src/engine/arch/inkling2/forward_gpu.cpp
    src/engine/arch/registry.cpp
    src/engine/engine_kvpool.cpp
    src/engine/moe_cache.cpp
    src/engine/engine_prefix_cache.cpp
    src/engine/pc_disk.cpp
    src/engine/pc_ram.cpp
    src/engine/sampler.cpp
    src/engine/guided.cpp
    # server: chat template, continuous batching scheduler, HTTP API
    src/server/chat.cpp
    src/server/chat_template.cpp
    src/server/media_fetch.cpp
    src/server/request.cpp
    src/server/response.cpp
    src/server/response_parser.cpp
    src/server/scheduler.cpp
    src/server/control.cpp
    src/server/server.cpp
    src/server/url_fetch.cpp
    # request-level pipelines + their HTTP endpoints (mechanism only; the
    # registry is empty by default)
    src/pipeline/registry.cpp
    src/server/pipeline_http.cpp
    # research probes + the research plane (see research/): the capture helpers
    # and pure host math live here so the server can serve them over RPC; the
    # C ABI wrappers around them stay in libsycl_infer.
    src/capi/errors.cpp
    research/ffn_capture.cpp
    research/ffn_pattern.cpp
    research/ffn_concepts.cpp
    src/server/capi_rpc.cpp
)
target_include_directories(sycl_infer_core PUBLIC
    src                       # so "device/device_profile.h" resolves everywhere
    src/common
    src/backend
    src/backend/cpu
    src/backend/gpu/kernels
    src/model
    src/mm
    src/engine
    src/server
    src/pipeline
    third_party
)
# The research plane also speaks the research C header and shares the C API's
# error helpers; both stay private to the core (libsycl_infer re-exports only
# the syi_* ABI).
target_include_directories(sycl_infer_core PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src/capi
    ${CMAKE_SOURCE_DIR}/research
    "${CMAKE_CURRENT_BINARY_DIR}"
)
add_dependencies(sycl_infer_core moe_dpas_ocl_zebin)
find_path(ZE_API_INCLUDE_DIR NAMES level_zero/ze_api.h)
find_library(ZE_LOADER_LIBRARY NAMES ze_loader)
if(ZE_API_INCLUDE_DIR AND ZE_LOADER_LIBRARY)
    target_compile_definitions(sycl_infer_core PRIVATE SI_HAVE_DPAS_OCL=1)
    target_include_directories(sycl_infer_core PRIVATE "${ZE_API_INCLUDE_DIR}")
    target_link_libraries(sycl_infer_core PRIVATE "${ZE_LOADER_LIBRARY}")
    message(STATUS "sycl-infer: DPAS OCL module enabled (${ZE_LOADER_LIBRARY})")
else()
    message(STATUS "sycl-infer: DPAS OCL module stubbed (Level Zero headers/library not found)")
endif()

# The CPU kernel library is plain host C++ with AVX2 / AVX-VNNI / AVX-512 target
# attributes; `-fno-sycl` (after the global -fsycl) keeps it out of the SYCL
# device pass, so <immintrin.h> and the intrinsics are compiled host-only.
set(SI_CPU_SOURCES
    src/common/cpu_isa.cpp
    src/backend/cpu/kernels/common.cpp
    src/backend/cpu/kernels/rmsnorm.cpp
    src/backend/cpu/kernels/embed.cpp
    src/backend/cpu/kernels/copy_row.cpp
    src/backend/cpu/kernels/gemv.cpp
    src/backend/cpu/kernels/qk_norm_rope.cpp
    src/backend/cpu/kernels/attn.cpp
    src/backend/cpu/kernels/conv.cpp
    src/backend/cpu/kernels/gdn.cpp
    src/backend/cpu/kernels/gated_norm.cpp
    src/backend/cpu/kernels/xq.cpp
    src/backend/cpu/kernels/dp4a.cpp
    src/backend/cpu/kernels/i8.cpp
    src/backend/cpu/kernels/moe.cpp
    src/backend/cpu/kernels/q4exp.cpp
    src/backend/cpu/kernels/qsa.cpp
    src/backend/cpu/kernels/inkling_vision.cpp
)
if(NOT SYCL_INFER_AOT)
    set_source_files_properties(${SI_CPU_SOURCES} PROPERTIES COMPILE_OPTIONS "-fno-sycl")
endif()

# The vendored llama.cpp Unicode tables keep one intentionally-unused helper;
# silence the warning here instead of editing third_party (clangd reads this
# from the compilation database too).
set_source_files_properties(third_party/unicode.cpp PROPERTIES COMPILE_OPTIONS "-Wno-unused-function")

# ------------------------------------------------------- oneDNN (opt-in GEMM)
# PF_GEMM_DNNL=1 runs the mode-2 prefill GEMMs through oneDNN's GPU int8
# matmul; the default path does not use it.  Additive: only the include dir,
# the library and an rpath entry so the binaries find libdnnl.so.
set(DNNL_ROOT "/opt/intel/oneapi/dnnl/2026.1" CACHE PATH "oneDNN install prefix")
find_library(DNNL_LIBRARY NAMES dnnl PATHS "${DNNL_ROOT}/lib" NO_DEFAULT_PATH)
if(NOT DNNL_LIBRARY)
    message(FATAL_ERROR "libdnnl not found under ${DNNL_ROOT}/lib")
endif()
target_include_directories(sycl_infer_core PRIVATE "${DNNL_ROOT}/include")
target_link_libraries(sycl_infer_core PUBLIC "${DNNL_LIBRARY}" si_aot_flags)

endif() # NOT SI_ROUTER_ONLY

# ------------------------------------------------- OpenSSL (remote https images)
# The HTTP server downloads `image_url` parts that point at http(s) URLs.  TLS
# needs cpp-httplib built with OpenSSL; without it plain http:// still works and
# https:// fails with an explicit error.  Found here so server.cpp sees the
# same macro everywhere it is used.  The router uses it too (its own upstream
# connections), and it is found outside the SYCL guard so the router-only
# build gets it as well.
find_package(OpenSSL QUIET)
if(OpenSSL_FOUND AND NOT SI_ROUTER_ONLY)
    target_compile_definitions(sycl_infer_core PUBLIC CPPHTTPLIB_OPENSSL_SUPPORT)
    target_link_libraries(sycl_infer_core PUBLIC OpenSSL::SSL OpenSSL::Crypto)
endif()

# ------------------------------------------------------------------- binaries
if(NOT SI_ROUTER_ONLY)
add_executable(sycl-infer src/main.cpp src/cli/bench.cpp src/cli/perplexity.cpp)
target_link_libraries(sycl-infer PRIVATE sycl_infer_core)
if(SYCL_INFER_AOT)
    set(SI_BENCH_AOT_DEFINE 1)
else()
    set(SI_BENCH_AOT_DEFINE 0)
endif()
target_compile_definitions(sycl-infer PRIVATE
    "SI_BENCH_GIT_REV=\"${SI_GIT_REV}\""
    "SI_AOT_BUILD=${SI_BENCH_AOT_DEFINE}"
    "SI_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\"")

# The MinerU two-step extraction is a reference/test client, not a server
# pipeline and not part of sycl-infer: it only uses the public model
# capabilities.  See docs/design/21-mineru-qwen2vl.md.
add_executable(sycl-infer-mineru
    tools/mineru/main.cpp
    tools/mineru/mineru.cpp
    tools/mineru/layout.cpp
)
target_include_directories(sycl-infer-mineru PRIVATE tools/mineru)
target_link_libraries(sycl-infer-mineru PRIVATE sycl_infer_core)
endif()

# --------------------------------------------------------------------- router
# The multi-model front end (docs/design/16-router.md).  It is a plain host
# C++23 program: no SYCL device pass, no oneDNN, and it does NOT link
# sycl_infer_core - so its container is tiny and its tests need neither a GPU
# nor a model.  `-fno-sycl` has to come after the global `-fsycl`, so it is a
# TARGET option, not a source property: source properties are directory
# scoped, and src/common/onnx_wire.cpp is also a source of si_onnx_core, which
# must keep the SYCL device pass.  A source-level -fno-sycl leaks into that
# target and makes an AOT build fail with "-fsycl-targets must be used in
# conjunction with -fsycl".
add_library(si_router_core STATIC
    src/router/config.cpp
    src/router/registry.cpp
    src/router/rpc_client.cpp
    src/router/supervisor.cpp
    src/router/proxy.cpp
    src/common/onnx_wire.cpp
)
if(NOT SI_ROUTER_ONLY)
    target_compile_options(si_router_core PRIVATE -fno-sycl)
endif()
target_include_directories(si_router_core PUBLIC src/router src/common third_party)
find_package(Threads REQUIRED)
target_link_libraries(si_router_core PUBLIC Threads::Threads)
if (OpenSSL_FOUND)
    target_compile_definitions(si_router_core PUBLIC CPPHTTPLIB_OPENSSL_SUPPORT)
    target_link_libraries(si_router_core PUBLIC OpenSSL::SSL OpenSSL::Crypto)
endif()

add_executable(sycl-infer-router src/router/main.cpp)
if(NOT SI_ROUTER_ONLY)
    target_compile_options(sycl-infer-router PRIVATE -fno-sycl)
    target_link_options(sycl-infer-router PRIVATE -fno-sycl)
endif()
target_link_libraries(sycl-infer-router PRIVATE si_router_core)

# ------------------------------------------------------ the ONNX model service
# The document-pipeline half of the engine: a service that runs the ONNX
# models (the layout detector, the OCR recogniser, the table segmenter) on
# the GPU and answers over HTTP.  The runtime is this project's own: an ONNX
# parser, a graph optimiser (constant folding and operator fusion) and a SYCL
# kernel library - all ahead-of-time compiled, so there is no runtime JIT.
#
# It is a SEPARATE binary (sycl-infer-onnx): the kernels are the only part
# that needs the device, and the service is useful without the LLM engine.
# The sources are NOT a separate tree: the graph/transforms live under
# src/model/onnx, the executor and kernels under src/backend/onnx, the
# service under src/server/onnx, and the wire protocol in src/common so the
# router can link it without SYCL or oneDNN.
option(SI_ONNX "build the ONNX model service (sycl-infer-onnx)" ON)
if(NOT SI_ROUTER_ONLY AND SI_ONNX)
    add_library(si_onnx_core STATIC
        src/model/onnx/proto.cpp
        src/model/onnx/graph.cpp
        src/model/onnx/transforms/pipeline.cpp
        src/model/onnx/transforms/transform_util.cpp
        src/model/onnx/transforms/conv_epilogue.cpp
        src/model/onnx/transforms/elementwise_activation.cpp
        src/model/onnx/transforms/matmul_bias.cpp
        src/model/onnx/transforms/mask_box.cpp
        src/backend/onnx/ops.cpp
        src/backend/onnx/ops_shape.cpp
        src/backend/onnx/ops_exec.cpp
        src/backend/onnx/kernels.cpp
        src/backend/onnx/conv_dnnl.cpp
        src/backend/onnx/exec.cpp
        src/backend/onnx/constant_fold.cpp
        src/backend/npu/npu_runtime.cpp
        src/backend/npu/const_eval.cpp
        src/backend/npu/npu_ir.cpp
        src/backend/npu/npu_executor.cpp
        src/common/onnx_wire.cpp
        src/server/onnx/service.cpp
        src/server/control.cpp
    )
    target_include_directories(si_onnx_core PUBLIC
        src
        src/model/onnx
        src/backend/onnx
        src/backend/npu
        third_party/level_zero_npu
        src/server/onnx
        src/server
        src/common
        src/device
        third_party)
    # The device profile: the kernels ask it for the work-group size the
    # card accepts.
    target_sources(si_onnx_core PRIVATE
        src/device/device_registry.cpp
        src/device/profiles/arc_a770.cpp
        src/device/profiles/iris_xe.cpp
    )
    find_package(Threads REQUIRED)
    find_path(ZE_API_INCLUDE_DIR NAMES level_zero/ze_api.h)
    if(ZE_API_INCLUDE_DIR)
        target_include_directories(si_onnx_core PUBLIC "${ZE_API_INCLUDE_DIR}/level_zero")
    endif()
    target_link_libraries(si_onnx_core PUBLIC Threads::Threads si_aot_flags ${CMAKE_DL_LIBS})
    # oneDNN for the group-1 f32 convolution path (conv_dnnl.cpp): the same
    # library the engine's int8 GEMM uses, and the same include/lib search
    # (DNNL_ROOT above).
    target_include_directories(si_onnx_core PRIVATE "${DNNL_ROOT}/include")
    target_link_libraries(si_onnx_core PUBLIC "${DNNL_LIBRARY}")
    if(OpenSSL_FOUND)
        target_compile_definitions(si_onnx_core PUBLIC CPPHTTPLIB_OPENSSL_SUPPORT)
        target_link_libraries(si_onnx_core PUBLIC OpenSSL::SSL OpenSSL::Crypto)
    endif()

    # Embedding models (GGUF BERT encoders such as BGE-M3) reuse the ONNX
    # runtime and the NPU executor.  They are a separate static library so
    # the LLM binary/C ABI can link them without pulling in the ONNX service
    # (which duplicates the device registry sources already in the core).
    add_library(si_embedding_core STATIC
        src/model/gguf.cpp
        src/embedding/sp_tokenizer.cpp
        src/embedding/bert_model.cpp
        src/embedding/embedding_engine.cpp
        src/embedding/embedding_http.cpp
        src/model/onnx/proto.cpp
        src/model/onnx/graph.cpp
        src/model/onnx/transforms/pipeline.cpp
        src/model/onnx/transforms/transform_util.cpp
        src/model/onnx/transforms/conv_epilogue.cpp
        src/model/onnx/transforms/elementwise_activation.cpp
        src/model/onnx/transforms/matmul_bias.cpp
        src/model/onnx/transforms/mask_box.cpp
        src/backend/onnx/ops.cpp
        src/backend/onnx/ops_shape.cpp
        src/backend/onnx/ops_exec.cpp
        src/backend/onnx/kernels.cpp
        src/backend/onnx/conv_dnnl.cpp
        src/backend/onnx/exec.cpp
        src/backend/onnx/constant_fold.cpp
        src/backend/npu/npu_runtime.cpp
        src/backend/npu/const_eval.cpp
        src/backend/npu/npu_ir.cpp
        src/backend/npu/npu_executor.cpp
        src/common/onnx_wire.cpp
    )
    target_include_directories(si_embedding_core PUBLIC
        src
        src/common
        src/model
        src/model/onnx
        src/backend
        src/backend/onnx
        src/backend/npu
        src/device
        src/server
        third_party
        third_party/level_zero_npu
        ${CMAKE_SOURCE_DIR}/include)
    if(ZE_API_INCLUDE_DIR)
        target_include_directories(si_embedding_core PUBLIC "${ZE_API_INCLUDE_DIR}/level_zero")
    endif()
    target_link_libraries(si_embedding_core PUBLIC Threads::Threads si_aot_flags ${CMAKE_DL_LIBS} "${DNNL_LIBRARY}")
    if(OpenSSL_FOUND)
        target_compile_definitions(si_embedding_core PUBLIC CPPHTTPLIB_OPENSSL_SUPPORT)
        target_link_libraries(si_embedding_core PUBLIC OpenSSL::SSL OpenSSL::Crypto)
    endif()
    target_link_libraries(sycl-infer PRIVATE si_embedding_core)

    add_executable(sycl-infer-onnx src/server/onnx/main.cpp)
    target_link_libraries(sycl-infer-onnx PRIVATE si_onnx_core)

    # In-process access to the same executor (no HTTP).  RapidDoc loads this
    # shared library through ctypes; the ONNX service remains a separate
    # binary for callers that want a process boundary.
    add_library(sycl_infer_onnx_c SHARED src/onnx_api/onnx_api.cpp)
    target_include_directories(sycl_infer_onnx_c
        PUBLIC include
        PRIVATE
            src
            src/model/onnx
            src/backend/onnx
            src/common
            third_party)
    target_compile_definitions(sycl_infer_onnx_c PRIVATE SYI_BUILD)
    target_link_libraries(sycl_infer_onnx_c PRIVATE si_onnx_core Threads::Threads)
    set_target_properties(sycl_infer_onnx_c PROPERTIES
        OUTPUT_NAME sycl_infer_onnx
        VERSION 1.0.0
        SOVERSION 1
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        POSITION_INDEPENDENT_CODE ON
        INSTALL_RPATH "$ORIGIN"
        BUILD_RPATH "$ORIGIN")
    if(UNIX AND NOT APPLE)
        target_link_options(sycl_infer_onnx_c PRIVATE
            -Wl,--as-needed
            -Wl,--version-script=${CMAKE_SOURCE_DIR}/cmake/sycl_infer_onnx.map)
    endif()
    install(TARGETS sycl_infer_onnx_c
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib
        RUNTIME DESTINATION bin)
    install(FILES include/sycl_infer/onnx.h
        DESTINATION include/sycl_infer)

    add_executable(test_onnx_api tests/onnx/test_onnx_api.cpp)
    target_link_libraries(test_onnx_api PRIVATE sycl_infer_onnx_c)
    set_target_properties(test_onnx_api PROPERTIES BUILD_RPATH "${CMAKE_BINARY_DIR}")
    if(UNIX AND NOT APPLE)
        target_link_options(test_onnx_api PRIVATE
            "-Wl,-rpath-link,/opt/intel/oneapi/compiler/2026.3/lib"
            "-Wl,-rpath-link,/opt/intel/oneapi/dnnl/2026.1/lib")
    endif()

    # A batch-invariance regression for the ONNX executor: the int64
    # Transpose that produces the layout model's `orders` used to index its
    # output in column-major order, which is an identity only at B=1 and
    # scrambled every later page of a batch.  The tiny fixture is checked in
    # (307 bytes), so this needs no model.
    add_executable(test_onnx_batch tests/onnx/test_onnx_batch.cpp)
    target_link_libraries(test_onnx_batch PRIVATE sycl_infer_onnx_c)
    target_compile_definitions(test_onnx_batch PRIVATE
        SI_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/onnx/data")
    set_target_properties(test_onnx_batch PROPERTIES BUILD_RPATH "${CMAKE_BINARY_DIR}")
    if(UNIX AND NOT APPLE)
        target_link_options(test_onnx_batch PRIVATE
            "-Wl,-rpath-link,/opt/intel/oneapi/compiler/2026.3/lib"
            "-Wl,-rpath-link,/opt/intel/oneapi/dnnl/2026.1/lib")
    endif()

    # The formula recogniser's split-K attention PV against a naive reference.
    # Hermetic (no model, no graph): D = 32/64, BH = 8/16, S = 1/64/144/1024/2500,
    # S = 1 bit-exact and the rest rel_rms < 1e-5.
    add_executable(test_onnx_pv tests/onnx/test_onnx_pv.cpp)
    target_link_libraries(test_onnx_pv PRIVATE si_onnx_core)

    # Every ONNX operator through the in-process C ABI: 103 tiny fixtures
    # covering all registered operators plus Loop/If.  The cases.json
    # manifest also records the operator list so a newly added operator
    # without a test is caught by the runner.
    add_executable(test_onnx_ops tests/onnx/test_onnx_ops.cpp)
    target_link_libraries(test_onnx_ops PRIVATE sycl_infer_onnx_c)
    target_include_directories(test_onnx_ops PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
    target_compile_definitions(test_onnx_ops PRIVATE
        SI_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/onnx/data")
    set_target_properties(test_onnx_ops PROPERTIES BUILD_RPATH "${CMAKE_BINARY_DIR}")
    if(UNIX AND NOT APPLE)
        target_link_options(test_onnx_ops PRIVATE
            "-Wl,-rpath-link,/opt/intel/oneapi/compiler/2026.3/lib"
            "-Wl,-rpath-link,/opt/intel/oneapi/dnnl/2026.1/lib")
    endif()

    # The independent NPU path: a checked-in tiny ONNX graph, compiled by the
    # NPU driver through the Level Zero graph extension and run on the device.
    # Skips itself when no NPU is present.
    add_executable(test_onnx_npu tests/onnx/test_onnx_npu.cpp)
    target_link_libraries(test_onnx_npu PRIVATE sycl_infer_onnx_c)
    target_compile_definitions(test_onnx_npu PRIVATE
        SI_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/onnx/data")
    set_target_properties(test_onnx_npu PROPERTIES BUILD_RPATH "${CMAKE_BINARY_DIR}")
endif()

# ------------------------------------------------------------------- C API
# libsycl_infer is the embeddable C ABI (docs/design/19-c-api.md).  It links the
# same engine core as the CLI but exports only syi_*; the version script keeps
# every C++ symbol hidden.  It is built as a shared library by default because
# that is what the Python binding and the SDK consume.
option(SI_C_API "build libsycl_infer (C ABI)" ON)
if(NOT SI_ROUTER_ONLY AND SI_C_API)
    add_library(sycl_infer_c SHARED
        src/capi/capi.cpp
        src/capi/capi_embedding.cpp
        # research-only C API + FFN capture (see research/); links into the same
        # shared object but has its own public header and stays out of the
        # inference sources above.
        research/capi_ffn.cpp
        research/capi_concepts.cpp
        research/capi_exports.cpp
    )
    target_include_directories(sycl_infer_c
        PUBLIC
            ${CMAKE_SOURCE_DIR}/include
        PRIVATE
            ${CMAKE_SOURCE_DIR}/src
            ${CMAKE_SOURCE_DIR}/src/capi
            ${CMAKE_SOURCE_DIR}/research
    )
    target_compile_definitions(sycl_infer_c PRIVATE SYI_BUILD)
    target_link_libraries(sycl_infer_c PRIVATE sycl_infer_core Threads::Threads)
    if(NOT SI_ROUTER_ONLY AND SI_ONNX)
        target_link_libraries(sycl_infer_c PRIVATE si_embedding_core)
    endif()
    set_target_properties(sycl_infer_c PROPERTIES
        OUTPUT_NAME sycl_infer
        VERSION 1.0.0
        SOVERSION 1
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        POSITION_INDEPENDENT_CODE ON
        INSTALL_RPATH "$ORIGIN"
        BUILD_RPATH "$ORIGIN")
    if(UNIX AND NOT APPLE)
        target_link_options(sycl_infer_c PRIVATE
            -Wl,--as-needed
            -Wl,--version-script=${CMAKE_SOURCE_DIR}/cmake/sycl_infer.map)
    endif()
    install(TARGETS sycl_infer_c
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib
        RUNTIME DESTINATION bin)
    install(FILES include/sycl_infer/sycl_infer.h
        DESTINATION include/sycl_infer)
    install(FILES include/sycl_infer/sycl_infer_research.h
        DESTINATION include/sycl_infer)
endif()

if(NOT SI_ROUTER_ONLY AND SI_C_API)
    add_executable(test_capi tests/capi/test_capi.cpp)
    target_link_libraries(test_capi PRIVATE sycl_infer_c)
    set_target_properties(test_capi PROPERTIES BUILD_RPATH "${CMAKE_BINARY_DIR}")
    if(UNIX AND NOT APPLE)
        # libdnnl's NEEDED libsvml/imf/intlc/irng live in the oneAPI compiler
        # tree; the test links the shared engine, so give ld their directories.
        target_link_options(test_capi PRIVATE
            "-Wl,-rpath-link,/opt/intel/oneapi/compiler/2026.3/lib"
            "-Wl,-rpath-link,/opt/intel/oneapi/dnnl/2026.1/lib")
    endif()

    # Research-only FFN capture C API test (model-backed, CPU).  Kept next to
    # the research sources, not under tests/, to keep research isolated.
    add_executable(test_capi_ffn research/test_capi_ffn.cpp)
    target_link_libraries(test_capi_ffn PRIVATE sycl_infer_c)
    set_target_properties(test_capi_ffn PROPERTIES BUILD_RPATH "${CMAKE_BINARY_DIR}")
    if(UNIX AND NOT APPLE)
        target_link_options(test_capi_ffn PRIVATE
            "-Wl,-rpath-link,/opt/intel/oneapi/compiler/2026.3/lib"
            "-Wl,-rpath-link,/opt/intel/oneapi/dnnl/2026.1/lib")
    endif()
endif()

# ------------------------------------------------------------------- tests
# Tests mirror the src/ layout: tests/model, tests/engine, tests/kernels (one
# source file per kernel stage, next to the test_gpu_stages runner).
set(SI_TEST_INCLUDE_DIRS tests/common)

function(si_add_test name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE sycl_infer_core)
    target_include_directories(${name} PRIVATE ${SI_TEST_INCLUDE_DIRS})
endfunction()

# Hermetic host-only tests: compile their own small source list with -fno-sycl
# and do not link sycl_infer_core.  That is what keeps the pipeline registry,
# its HTTP endpoints and the MinerU layout grammar runnable with no GPU, no
# GGUF and no device pass.
function(si_add_host_test name)
    add_executable(${name} ${ARGN})
    if(NOT SI_ROUTER_ONLY)
        # Target-scoped, not set_source_files_properties: a source-property
        # -fno-sycl is directory-scoped and leaks into sycl_infer_core when the
        # same .cpp (media_fetch/url_fetch/pipeline_http) is also a core source,
        # which makes an AOT build fail with "-fsycl-targets must be used in
        # conjunction with -fsycl".
        target_compile_options(${name} PRIVATE -fno-sycl)
        target_link_options(${name} PRIVATE -fno-sycl)
    endif()
    target_include_directories(${name} PRIVATE
        ${SI_TEST_INCLUDE_DIRS}
        third_party
        src
        src/pipeline
        src/model
        src/engine
        src/server
        tools/mineru)
    target_link_libraries(${name} PRIVATE Threads::Threads)
endfunction()

# The router's tests link si_router_core, not sycl_infer_core: they must run
# without a GPU, without a model and without the SYCL runtime.
function(si_add_router_test name)
    add_executable(${name} ${ARGN})
    if(NOT SI_ROUTER_ONLY)
        # Target-scoped for the same reason as si_add_host_test: onnx_wire.cpp
        # is also a sycl_infer_core / si_onnx_core source.
        target_compile_options(${name} PRIVATE -fno-sycl)
        target_link_options(${name} PRIVATE -fno-sycl)
    endif()
    target_include_directories(${name} PRIVATE ${SI_TEST_INCLUDE_DIRS} third_party src/router)
    target_link_libraries(${name} PRIVATE si_router_core)
endfunction()

# dev/ benchmark harnesses (off by default: they are measurement tools, not
# part of the shipped build, and each one re-lowers the device image at link).
option(SI_DEV_BENCH "build the dev/ measurement harnesses" OFF)
if (SI_DEV_BENCH)
  si_add_test(bench_mtp dev/bench_mtp.cpp)
endif()

if(NOT SI_ROUTER_ONLY)

# Embedding tests: the tokenizer test is hermetic (synthetic GGUF KV), the
# BGE-M3 test is model-backed and selects its backend with TEST_EMBED_DEVICE.
if(SI_ONNX)
  si_add_host_test(test_embed_tokenizer
      tests/embedding/test_embed_tokenizer.cpp
      src/embedding/sp_tokenizer.cpp
      src/model/gguf.cpp)
  si_add_test(test_embed_bge tests/embedding/test_embed_bge.cpp)
  target_link_libraries(test_embed_bge PRIVATE si_embedding_core)
endif()

si_add_test(test_tokenizer   tests/model/test_tokenizer.cpp)
si_add_test(test_chat_template tests/model/test_chat_template.cpp)
si_add_test(test_response_parser tests/server/test_response_parser.cpp)
si_add_test(test_request_parse  tests/server/test_request_parse.cpp)
si_add_test(test_response_json   tests/server/test_response_json.cpp)
si_add_test(test_sse_cancel     tests/server/test_sse_cancel.cpp)
si_add_test(test_control         tests/server/test_control.cpp)
si_add_test(test_url_fetch     tests/server/test_url_fetch.cpp)
si_add_test(test_sampler tests/engine/test_sampler.cpp)
si_add_host_test(test_score_math tests/common/test_score_math.cpp)
si_add_host_test(test_bench_opts tests/common/test_bench_opts.cpp)
si_add_host_test(test_llama_ppl tests/common/test_llama_ppl.cpp)
si_add_test(test_guided  tests/engine/test_guided.cpp)
si_add_test(test_sched   tests/engine/test_sched.cpp)
si_add_test(test_capi_rpc tests/server/test_capi_rpc.cpp)
target_include_directories(test_capi_rpc PRIVATE ${CMAKE_SOURCE_DIR}/research)
si_add_test(test_q4_batch tests/engine/test_q4_batch.cpp)
si_add_test(test_q4_concurrent tests/engine/test_q4_concurrent.cpp)
si_add_test(test_q4_graph tests/engine/test_q4_graph.cpp)
si_add_test(test_moe_dpas_ocl tests/backend/gpu/kernels/test_moe_dpas_ocl.cpp)
si_add_test(test_moe_raw_native tests/backend/gpu/kernels/test_moe_raw_native.cpp)
si_add_test(test_inkling2_batch tests/engine/test_inkling2_batch.cpp)
si_add_test(test_inkling2_spec tests/engine/test_inkling2_spec.cpp)
si_add_test(test_ds41_spec tests/engine/test_ds41_spec.cpp)
si_add_test(test_q4_verify tests/engine/test_q4_verify.cpp)
si_add_test(test_q4_pp tests/engine/test_q4_pp.cpp)
si_add_test(test_q4exp_mtp_accept tests/engine/test_q4exp_mtp_accept.cpp)
si_add_test(test_27b_prefill tests/engine/test_27b_prefill.cpp)
si_add_test(test_multimodal  tests/mm/test_multimodal.cpp)
si_add_test(test_mm_step     tests/mm/test_mm_step.cpp)
si_add_test(test_inkling_vision tests/mm/test_inkling_vision.cpp)
si_add_test(test_vision_batch tests/mm/test_vision_batch.cpp)
si_add_test(test_compare     tests/model/test_compare.cpp)
si_add_test(test_pc_disk     tests/backend/cpu/test_pc_disk.cpp)
si_add_test(test_pc_ram      tests/backend/cpu/test_pc_ram.cpp)
si_add_test(test_cpuref      tests/backend/cpu/test_cpuref.cpp)
si_add_test(test_pc_cpu      tests/backend/cpu/test_pc_cpu.cpp)
si_add_test(test_cpu_gemv    tests/backend/cpu/kernels/test_cpu_gemv.cpp)
si_add_test(test_cpu_gdn     tests/backend/cpu/kernels/test_cpu_gdn.cpp)
si_add_test(test_cpu_elementwise_units tests/backend/cpu/kernels/test_cpu_elementwise_units.cpp)
si_add_test(test_cpu_attn_units tests/backend/cpu/kernels/test_cpu_attn_units.cpp)
si_add_test(test_cpu_inkling_units tests/backend/cpu/kernels/test_cpu_inkling_units.cpp)
si_add_test(test_cpu_gemv_units tests/backend/cpu/kernels/test_cpu_gemv_units.cpp)
si_add_test(test_cpu_moe_qsa_units tests/backend/cpu/kernels/test_cpu_moe_qsa_units.cpp)
si_add_test(test_cpu_q4_units tests/backend/cpu/kernels/test_cpu_q4_units.cpp)
si_add_test(test_cpu_ds41_units tests/backend/cpu/kernels/test_cpu_ds41_units.cpp)
si_add_test(test_cpu_par_units tests/backend/cpu/kernels/test_cpu_par_units.cpp)
si_add_test(test_forward     tests/backend/gpu/test_forward.cpp)
si_add_test(test_gpu_vs_ref  tests/backend/gpu/test_gpu_vs_ref.cpp)
si_add_test(test_pc_gpu      tests/backend/gpu/test_pc_gpu.cpp)
si_add_test(test_pc_ram_gpu  tests/backend/gpu/test_pc_ram_gpu.cpp)
si_add_test(test_enc_own     tests/mm/test_enc_own.cpp)
si_add_test(test_dev_profile tests/backend/cpu/test_dev_profile.cpp)
si_add_test(test_dev_resolve tests/backend/gpu/test_dev_resolve.cpp)
si_add_test(test_gemv        tests/backend/gpu/kernels/test_gemv.cpp)
si_add_test(test_gemv_dec_vt tests/backend/gpu/kernels/test_gemv_dec_vt.cpp)
si_add_test(test_dense_native tests/backend/gpu/kernels/test_dense_native.cpp)
si_add_test(test_dense_stores tests/backend/gpu/kernels/test_dense_stores.cpp)
add_executable(bench_dense_native tests/backend/gpu/kernels/bench_dense_native.cpp)
target_link_libraries(bench_dense_native PRIVATE sycl_infer_core)
si_add_test(test_q2_0_gemv   tests/backend/gpu/kernels/test_q2_0_gemv.cpp)
si_add_test(test_iq_dequant  tests/backend/gpu/kernels/test_iq_dequant.cpp)
si_add_test(test_gemv_stride tests/backend/gpu/kernels/test_gemv_stride.cpp)
si_add_test(test_quant_audit tests/backend/gpu/kernels/test_quant_audit.cpp)
si_add_test(test_w4          tests/model/test_w4.cpp)
si_add_test(test_w4_ls       tests/model/test_w4_ls.cpp)
si_add_test(test_hparams     tests/model/test_hparams.cpp)
si_add_test(test_dspark_loader tests/model/test_dspark_loader.cpp)
si_add_test(test_ds41_dspark_model tests/model/test_ds41_dspark_model.cpp)
si_add_test(test_model_profile tests/model/test_model_profile.cpp)
si_add_test(test_f16conv     tests/model/test_f16conv.cpp)
si_add_test(test_yarn        tests/common/test_yarn.cpp)
si_add_test(test_kv_type     tests/backend/gpu/kernels/test_kv_type.cpp)
si_add_test(test_chat_builtin tests/server/test_chat_builtin.cpp)
si_add_test(test_chat_deepseek tests/server/test_chat_deepseek.cpp)
si_add_test(test_quant_synth tests/model/test_quant_synth.cpp)
si_add_test(test_q20_bf16_pack tests/model/test_q20_bf16_pack.cpp)
si_add_test(test_w8_layout   tests/model/test_w8_layout.cpp)
si_add_test(test_w4_gemm     tests/backend/gpu/kernels/test_w4_gemm.cpp)
si_add_test(test_k5_gemv     tests/backend/gpu/kernels/test_k5_gemv.cpp)
si_add_test(test_q3_gemv     tests/backend/gpu/kernels/test_q3_gemv.cpp)
si_add_test(test_q20_bf16_gemv tests/backend/gpu/kernels/test_q20_bf16_gemv.cpp)
si_add_test(test_w4_vs_i8    tests/backend/gpu/kernels/test_w4_vs_i8.cpp)
si_add_test(test_w4_vs_cpuref tests/engine/test_w4_vs_cpuref.cpp)
si_add_test(test_w4_topk     tests/engine/test_w4_topk.cpp)
si_add_test(test_decode_vs_prefill tests/engine/test_decode_vs_prefill.cpp)
si_add_test(test_dp4a        tests/backend/gpu/kernels/test_dp4a_gemm.cpp)
si_add_test(test_moe_kernels tests/backend/gpu/kernels/test_moe_kernels.cpp)
si_add_test(test_moe_tiled   tests/backend/gpu/kernels/test_moe_tiled.cpp)
si_add_test(test_q4_ple        tests/backend/gpu/kernels/test_q4_ple.cpp)
si_add_test(test_moe_grp_q6  tests/backend/gpu/kernels/test_moe_grp_q6.cpp)
si_add_test(test_moe_grp_sb128 tests/backend/gpu/kernels/test_moe_grp_sb128.cpp)
si_add_test(test_moe_ref tests/model/test_moe_ref.cpp)
si_add_test(test_dflash_kernels tests/backend/gpu/kernels/test_dflash_kernels.cpp)
si_add_test(test_dspark_kernels tests/backend/gpu/kernels/test_dspark_kernels.cpp)
si_add_test(test_spec        tests/engine/test_spec.cpp)
si_add_test(test_arch_ops    tests/engine/test_arch_ops.cpp)

# Pipeline mechanism and the MinerU grammar: hermetic and engine-free.
si_add_host_test(test_pipeline_registry
    src/pipeline/registry.cpp
    tests/pipeline/test_pipeline_registry.cpp)
si_add_host_test(test_pipeline_route
    src/server/pipeline_http.cpp
    src/pipeline/registry.cpp
    src/server/media_fetch.cpp
    src/server/url_fetch.cpp
    tests/server/test_pipeline_route.cpp)
si_add_host_test(test_mineru_layout
    tools/mineru/layout.cpp
    tests/tools/test_mineru_layout.cpp)

# ds41's model-owned prefix cache: the prefix hashing and LRU bookkeeping are
# header-only, so this needs no GGUF and no GPU.
si_add_host_test(test_ds41_pc tests/engine/test_ds41_pc.cpp)
si_add_test(test_ds41_plan tests/engine/test_ds41_plan.cpp)
# ds41 Engram cache: option/MB resolution, static auto IO selection, O_DIRECT
# window math, io_uring batch path, pread/mmap fallbacks.  gguf.cpp +
# engram_cache.cpp are SYCL-free.
si_add_host_test(test_ds41_engram
    src/engine/engram_cache.cpp
    src/engine/arch/deepseek41/engram_cache.cpp
    src/backend/cpu/kernels/common.cpp
    src/common/cpu_isa.cpp
    src/model/gguf.cpp
    tests/engine/test_ds41_engram.cpp)
target_include_directories(test_ds41_engram PRIVATE
    ${CMAKE_SOURCE_DIR}/src/common
    ${CMAKE_SOURCE_DIR}/src/backend/cpu
    ${CMAKE_SOURCE_DIR}/src/backend)
# Shared Engram/PLE table cache: direct-mapped collisions, dedup, cap=0,
# out stride, prefetch, static auto IO selection (full RAM / resident flag /
# explicit overrides / fallbacks), pread/mmap and io_uring fallback aggregation,
# stats and parallel hit copy.  No GPU, no model.
si_add_host_test(test_engram_cache
    src/engine/engram_cache.cpp
    src/backend/cpu/kernels/common.cpp
    src/common/cpu_isa.cpp
    src/model/gguf.cpp
    tests/engine/test_engram_cache.cpp)
target_include_directories(test_engram_cache PRIVATE
    ${CMAKE_SOURCE_DIR}/src/common
    ${CMAKE_SOURCE_DIR}/src/backend/cpu
    ${CMAKE_SOURCE_DIR}/src/backend)

# Split-GGUF loading, including a metadata-only shard (n_tensors == 0, header ends
# at EOF).  gguf.cpp is SYCL-free, so this stays a host test: no GPU, no model.
si_add_host_test(test_gguf_split
    src/model/gguf.cpp
    tests/model/test_gguf_split.cpp)

si_add_test(test_ds41_ops    tests/backend/gpu/kernels/test_ds41_ops.cpp)
si_add_test(test_inkling_ops tests/backend/gpu/kernels/test_inkling_ops.cpp)
si_add_test(test_inkling2_units tests/backend/gpu/kernels/test_inkling2_units.cpp)
si_add_test(test_inkling2_xmx_units tests/backend/gpu/kernels/test_inkling2_xmx_units.cpp)
si_add_test(test_inkling2_moe_units tests/backend/gpu/kernels/test_inkling2_moe_units.cpp)
si_add_test(test_inkling_tower tests/backend/gpu/kernels/test_inkling_tower.cpp)
si_add_test(test_kernel_units tests/backend/gpu/kernels/test_kernel_units.cpp)
si_add_test(test_kernel_units_native tests/backend/gpu/kernels/test_kernel_units_native.cpp)
si_add_test(test_kernel_units_moe_qsa tests/backend/gpu/kernels/test_kernel_units_moe_qsa.cpp)
si_add_test(test_kernel_units_moe2 tests/backend/gpu/kernels/test_kernel_units_moe2.cpp)
si_add_test(test_kernel_units_attn2 tests/backend/gpu/kernels/test_kernel_units_attn2.cpp)
si_add_test(test_moe_batch_units tests/backend/gpu/kernels/test_moe_batch_units.cpp)
si_add_test(test_vit_m_bucket tests/backend/gpu/kernels/test_vit_m_bucket.cpp)
si_add_test(test_gpu_stages
    tests/backend/gpu/kernels/test_gpu_stages.cpp
    tests/backend/gpu/kernels/rmsnorm_stage.cpp
    tests/backend/gpu/kernels/embed_stage.cpp
    tests/backend/gpu/kernels/qk_norm_rope_stage.cpp
    tests/backend/gpu/kernels/attn_stage.cpp
    tests/backend/gpu/kernels/conv_stage.cpp
    tests/backend/gpu/kernels/gdn_stage.cpp
    tests/backend/gpu/kernels/gated_norm_stage.cpp
    tests/backend/gpu/kernels/ds41_new_stage.cpp
)
si_add_host_test(test_q4_pp_units tests/engine/test_q4_pp_units.cpp)

endif() # NOT SI_ROUTER_ONLY

# The router's tests: they need neither SYCL nor a GPU, so they exist in every
# build (including the router-only one the container image uses).
si_add_router_test(test_router_config    tests/router/test_router_config.cpp)
si_add_router_test(test_router_proxy     tests/router/test_router_proxy.cpp)
si_add_router_test(test_router_supervisor tests/router/test_router_supervisor.cpp)
si_add_router_test(test_router_control   tests/router/test_router_control.cpp)

if(BUILD_TESTING)
    if(NOT SI_ROUTER_ONLY)
        foreach(name IN ITEMS test_response_parser test_request_parse test_response_json test_sampler test_guided test_pc_disk test_pc_ram test_cpu_gdn test_cpu_elementwise_units test_cpu_attn_units test_cpu_gemv_units test_cpu_moe_qsa_units test_cpu_q4_units test_cpu_ds41_units test_cpu_par_units test_q4_pp_units test_sse_cancel test_control test_hparams test_model_profile test_f16conv test_yarn test_kv_type test_chat_builtin test_chat_deepseek test_quant_synth test_q20_bf16_pack test_w8_layout test_dev_profile test_mm_step test_vision_batch test_pipeline_registry test_pipeline_route test_mineru_layout test_ds41_pc test_ds41_plan test_ds41_engram test_engram_cache test_gguf_split test_dspark_loader test_arch_ops test_embed_tokenizer test_inkling_vision test_cpu_inkling_units)
            add_test(NAME ${name} COMMAND ${name})
            set_tests_properties(${name} PROPERTIES LABELS "hermetic;cpu")
        endforeach()
    endif()
    # The router's tests are hermetic in every build.
    foreach(name IN ITEMS test_router_config test_router_proxy test_router_supervisor test_router_control)
        add_test(NAME ${name} COMMAND ${name})
        set_tests_properties(${name} PROPERTIES LABELS "hermetic;cpu")
    endforeach()
    # The architecture-boundary gate: the generic engine/model files must not
    # name or dispatch on an architecture.  Hermetic (a source scan, no GPU).
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME arch_boundaries COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/ci/check_arch_boundaries.py)
        set_tests_properties(arch_boundaries PROPERTIES LABELS "hermetic")
        # Every kernel launcher has a unit test (or a tracked !integration row
        # with a reason and the test that covers it).  See AGENTS.md.
        add_test(NAME kernel_coverage COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/ci/check_kernel_coverage.py)
        set_tests_properties(kernel_coverage PROPERTIES LABELS "hermetic")
        # Every PF_* env read in src/ has a documented A/B reference, or an
        # explicit allowlist row for an internal/diagnostic knob.  Hermetic.
        add_test(NAME env_docs COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/ci/check_env_docs.py)
        set_tests_properties(env_docs PROPERTIES LABELS "hermetic")
    endif()
    if(NOT SI_ROUTER_ONLY)
        # The CLI's own contract: --help exits 0 and documents the flags a
        # script would use; an unknown flag is an error, not silently ignored.
        add_test(NAME test_cli_help COMMAND sycl-infer --help)
        set_tests_properties(test_cli_help PROPERTIES LABELS "hermetic;cli"
            PASS_REGULAR_EXPRESSION "--max-slots")
        add_test(NAME test_cli_unknown COMMAND sycl-infer --not-a-real-flag)
        set_tests_properties(test_cli_unknown PROPERTIES LABELS "hermetic;cli"
            PASS_REGULAR_EXPRESSION "unknown option")
        # The opt-in --head-split was parsed but never implemented (AGENTS.md
        # records the change as deliberately not made); it must not look like a
        # working switch.
        add_test(NAME test_cli_head_split_gone COMMAND sycl-infer --head-split)
        set_tests_properties(test_cli_head_split_gone PROPERTIES LABELS "hermetic;cli"
            PASS_REGULAR_EXPRESSION "unknown option")
        add_test(NAME test_cli_bad_device COMMAND sycl-infer --device tpu)
        set_tests_properties(test_cli_bad_device PROPERTIES LABELS "hermetic;cli"
            PASS_REGULAR_EXPRESSION "expects cpu")
        add_test(NAME test_video_hermetic COMMAND test_multimodal --video-only)
        set_tests_properties(test_video_hermetic PROPERTIES LABELS "hermetic;media")
    endif()

    # One binary, three processes: url_fetch_mode() caches its answer in a
    # static, so each policy needs its own process.  The test sets/clears the
    # env itself, so an ambient PF_MM_URL_FETCH cannot skew the default case.
    if(NOT SI_ROUTER_ONLY)
        foreach(mode default public private)
            add_test(NAME test_url_fetch_${mode} COMMAND test_url_fetch 18141 ${mode})
            set_tests_properties(test_url_fetch_${mode} PROPERTIES LABELS "hermetic;cpu")
        endforeach()
    endif()

    # Model-backed tests are explicit: a machine without the GGUF or GPU must
    # not claim a green run by silently skipping them.  Keep the 27B split out
    # of the default ctest selection (it requires both A770s and a draft GGUF).
    # Embedding model path (BGE-M3 GGUF).  Registered separately from the GPU
    # tests because it is useful on a CPU-only machine too.
    set(SI_TEST_EMBED_MODEL "" CACHE FILEPATH "BGE-M3 GGUF for the embedding test")
    if(SI_ONNX AND SI_TEST_EMBED_MODEL)
        add_test(NAME test_embed_bge COMMAND test_embed_bge "${SI_TEST_EMBED_MODEL}")
        set_tests_properties(test_embed_bge PROPERTIES LABELS "model;embedding")
    endif()

    option(SI_REGISTER_GPU_TESTS "register GPU/model-backed tests with CTest" OFF)
    set(SI_TEST_08B_MODEL "" CACHE FILEPATH "0.8B GGUF for GPU tests")
    set(SI_TEST_27B_MODEL "" CACHE FILEPATH "27B GGUF for two-GPU tests")
    set(SI_TEST_DFLASH_MODEL "" CACHE FILEPATH "DFlash2 GGUF for speculative tests")
    # The model-owned tier.  These binaries were built and never registered, so
    # a green `ctest -L gpu` said nothing about qwen4exp, deepseek41 or
    # inkling2 - the models existed in the tree and outside the regression net.
    set(SI_TEST_Q4_MODEL "" CACHE FILEPATH "qwen4exp (Qwen3.8-Flash-Next) shard-1 GGUF")
    set(SI_TEST_Q4_35B_MODEL "" CACHE FILEPATH "Qwen4-35B-A3B GGUF (bundled NextN block) for the MTP acceptance test")
    set(SI_TEST_INK_MODEL "" CACHE FILEPATH "Inkling-2-Mini GGUF")
    set(SI_TEST_INK_DRAFT_MODEL "" CACHE FILEPATH "DSpark drafter GGUF for Inkling-2")
    set(SI_TEST_MM_MODEL "" CACHE FILEPATH "text GGUF for the multimodal test")
    set(SI_TEST_MM_PROJ "" CACHE FILEPATH "mmproj GGUF for the multimodal test")
    if(SI_REGISTER_GPU_TESTS)
        if(NOT EXISTS "${SI_TEST_08B_MODEL}")
            message(FATAL_ERROR "SI_REGISTER_GPU_TESTS requires SI_TEST_08B_MODEL")
        endif()
        # test_capi_rpc forces the CPU backend (it needs no GPU), but it still needs the
# 0.8B GGUF, so it lives with the model-backed tests.
foreach(name IN ITEMS test_ds41_ops test_gpu_stages test_gpu_vs_ref test_forward test_decode_vs_prefill test_pc_gpu test_sched test_dev_resolve test_capi_rpc)
            add_test(NAME ${name} COMMAND ${name} "${SI_TEST_08B_MODEL}")
            set_tests_properties(${name} PROPERTIES LABELS "gpu;model-0.8b")
        endforeach()
        # These kernel tests need the GPU but no model; they were built and
        # never registered, so a regression could only be found by running the
        # binary by hand.
        foreach(name IN ITEMS test_kernel_units test_kernel_units_native test_kernel_units_moe_qsa test_kernel_units_moe2 test_kernel_units_attn2 test_moe_batch_units test_moe_dpas_ocl test_moe_raw_native test_vit_m_bucket test_moe_kernels test_moe_tiled test_moe_grp_q6 test_moe_grp_sb128 test_enc_own test_dflash_kernels test_dspark_kernels test_inkling_ops test_inkling_tower test_inkling2_units test_inkling2_moe_units)
            add_test(NAME ${name} COMMAND ${name})
            # GPU-only (no model), and test_moe_tiled is >15 min under JIT:
            # keep them out of -L hermetic so that label stays CPU-only and fast.
            set_tests_properties(${name} PROPERTIES LABELS "gpu;kernel")
        endforeach()
        if(SI_C_API)
            add_test(NAME test_capi COMMAND test_capi "${SI_TEST_08B_MODEL}")
            set_tests_properties(test_capi PROPERTIES LABELS "cpu;model-0.8b")
        endif()
        # Was a known failure with a WILL_FAIL waiver: a prefix-cache warm resume
        # on the CPU partition gave argmax 248046/198 with logits max|diff| ~3.2-3.8.
        # Root cause: cpu_backend::synchronize() was an empty override, so
        # engine::sync_all() was a no-op on the CPU path and the block
        # serialize/deserialize let an asynchronous queue::memcpy outlive the host
        # std::vector it was reading from - a heap use-after-free, reported by glibc
        # as a corrupted chunk at an unrelated free.  It now passes, so the waiver
        # is gone and it is an ordinary test like the rest.
        if(SI_ONNX)
            add_test(NAME test_onnx_batch COMMAND test_onnx_batch)
            add_test(NAME test_onnx_pv COMMAND test_onnx_pv)
            add_test(NAME test_onnx_ops COMMAND test_onnx_ops)
            set_tests_properties(test_onnx_batch test_onnx_pv test_onnx_ops
                PROPERTIES LABELS "hermetic;gpu;onnx")
        endif()
        add_test(NAME test_pc_cpu COMMAND test_pc_cpu "${SI_TEST_08B_MODEL}")
        set_tests_properties(test_pc_cpu PROPERTIES LABELS "cpu;model-0.8b")
        if(SI_TEST_27B_MODEL)
            if(NOT EXISTS "${SI_TEST_27B_MODEL}")
                message(FATAL_ERROR "SI_TEST_27B_MODEL does not exist")
            endif()
            add_test(NAME test_27b_vs_ref COMMAND test_w4_vs_cpuref "${SI_TEST_27B_MODEL}")
            add_test(NAME test_27b_decode_vs_prefill COMMAND test_decode_vs_prefill "${SI_TEST_27B_MODEL}")
            set_tests_properties(test_27b_vs_ref test_27b_decode_vs_prefill
                PROPERTIES LABELS "gpu;model-27b" ENVIRONMENT "TEST_LAYER_MAP=0-31:gpu.0,32-63:gpu.1")
            if(SI_TEST_DFLASH_MODEL)
                if(NOT EXISTS "${SI_TEST_DFLASH_MODEL}")
                    message(FATAL_ERROR "SI_TEST_DFLASH_MODEL does not exist")
                endif()
                add_test(NAME test_27b_spec COMMAND test_spec "${SI_TEST_27B_MODEL}" "${SI_TEST_DFLASH_MODEL}")
                set_tests_properties(test_27b_spec PROPERTIES LABELS "gpu;model-27b;spec"
                    ENVIRONMENT "TEST_LAYER_MAP=0-31:gpu.0,32-63:gpu.1")
            endif()
            add_test(NAME test_27b_prefill COMMAND test_27b_prefill "${SI_TEST_27B_MODEL}")
            set_tests_properties(test_27b_prefill PROPERTIES LABELS "gpu;model-27b"
                ENVIRONMENT "TEST_LAYER_MAP=0-31:gpu.0,32-63:gpu.1")
        endif()
        # The model-owned tier: the batch oracle of each model-owned forward and
        # the qwen4exp verify cost report.  They are the named evidence of the
        # capability contract's batched-decode row, so they have to be in the
        # net, not only reachable by hand.
        if(SI_TEST_Q4_MODEL)
            if(NOT EXISTS "${SI_TEST_Q4_MODEL}")
                message(FATAL_ERROR "SI_TEST_Q4_MODEL does not exist")
            endif()
            add_test(NAME test_q4_batch COMMAND test_q4_batch "${SI_TEST_Q4_MODEL}")
            set_tests_properties(test_q4_batch PROPERTIES LABELS "gpu;model-q4exp"
                ENVIRONMENT "TEST_LAYER_MAP=0-23:gpu.0,24-47:gpu.1")
            add_test(NAME test_q4_verify COMMAND test_q4_verify "${SI_TEST_Q4_MODEL}")
            set_tests_properties(test_q4_verify PROPERTIES LABELS "gpu;model-q4exp"
                ENVIRONMENT "TEST_LAYER_MAP=0-23:gpu.0,24-47:gpu.1")
        endif()
        if(SI_TEST_Q4_35B_MODEL)
            if(NOT EXISTS "${SI_TEST_Q4_35B_MODEL}")
                message(FATAL_ERROR "SI_TEST_Q4_35B_MODEL does not exist")
            endif()
            add_test(NAME test_q4exp_mtp_accept COMMAND test_q4exp_mtp_accept "${SI_TEST_Q4_35B_MODEL}"
                "0-16:gpu.0,17-39:gpu.1" 256)
            set_tests_properties(test_q4exp_mtp_accept PROPERTIES LABELS "gpu;model-q4exp;spec"
                ENVIRONMENT "MVMB=16000;ENGR=20000")
            add_test(NAME test_q4_graph COMMAND test_q4_graph "${SI_TEST_Q4_35B_MODEL}"
                "0-16:gpu.0,17-39:gpu.1" 128)
            set_tests_properties(test_q4_graph PROPERTIES LABELS "gpu;model-q4exp"
                ENVIRONMENT "PF_HEAD_U4=0;PF_MOE_DOWN_I8=0")
            add_test(NAME test_q4_pp COMMAND test_q4_pp "${SI_TEST_Q4_35B_MODEL}")
            set_tests_properties(test_q4_pp PROPERTIES LABELS "gpu;model-q4exp"
                ENVIRONMENT "TEST_LAYER_MAP=0-19:gpu.0,20-39:gpu.1;PF_PREFIX_CACHE=1")
            add_test(NAME test_q4_concurrent COMMAND test_q4_concurrent "${SI_TEST_Q4_35B_MODEL}")
            set_tests_properties(test_q4_concurrent PROPERTIES LABELS "gpu;model-q4exp"
                ENVIRONMENT "TEST_LAYER_MAP=0-19:gpu.0,20-39:gpu.1;PF_PREFIX_CACHE=1")
        endif()
        if(SI_TEST_INK_MODEL)
            if(NOT EXISTS "${SI_TEST_INK_MODEL}")
                message(FATAL_ERROR "SI_TEST_INK_MODEL does not exist")
            endif()
            add_test(NAME test_inkling2_batch COMMAND test_inkling2_batch "${SI_TEST_INK_MODEL}")
            set_tests_properties(test_inkling2_batch PROPERTIES LABELS "gpu;model-inkling2"
                ENVIRONMENT "TEST_LAYER_MAP=0-11:gpu.0,12-23:gpu.1")
            if(SI_TEST_INK_DRAFT_MODEL)
                if(NOT EXISTS "${SI_TEST_INK_DRAFT_MODEL}")
                    message(FATAL_ERROR "SI_TEST_INK_DRAFT_MODEL does not exist")
                endif()
                add_test(NAME test_inkling2_spec COMMAND test_inkling2_spec "${SI_TEST_INK_MODEL}"
                    "${SI_TEST_INK_DRAFT_MODEL}")
                set_tests_properties(test_inkling2_spec PROPERTIES LABELS "gpu;model-inkling2;spec"
                    ENVIRONMENT "TEST_LAYER_MAP=0-11:gpu.0,12-23:gpu.1")
            endif()
        endif()
        if(SI_TEST_MM_MODEL AND SI_TEST_MM_PROJ)
            if(NOT EXISTS "${SI_TEST_MM_MODEL}" OR NOT EXISTS "${SI_TEST_MM_PROJ}")
                message(FATAL_ERROR "SI_TEST_MM_MODEL / SI_TEST_MM_PROJ do not exist")
            endif()
            add_test(NAME test_multimodal COMMAND test_multimodal "${SI_TEST_MM_MODEL}" "${SI_TEST_MM_PROJ}")
            set_tests_properties(test_multimodal PROPERTIES LABELS "gpu;model-mm")
        endif()
    endif()
    if(SI_ONNX)
        add_test(NAME test_onnx_npu COMMAND test_onnx_npu)
        set_tests_properties(test_onnx_npu PROPERTIES LABELS "npu;onnx")
    endif()
endif()
