set(SOURCE_LIST
include/cpu/state.h
include/cpu/common.h
include/cpu/functions.h
include/cpu/impl/dynarmic_cpu.h
include/cpu/impl/interface.h
include/cpu/disasm/functions.h
include/cpu/disasm/state.h

src/disasm.cpp
src/cpu.cpp
src/dynarmic_cpu.cpp
)

add_library(
cpu
STATIC
${SOURCE_LIST}
)

source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR} FILES ${SOURCE_LIST})

target_include_directories(cpu PUBLIC include)
target_link_libraries(cpu PUBLIC mem util)
target_link_libraries(cpu PRIVATE dynarmic capstone merry::mcl)

# Threaded interpreter (no JIT), built on arm64 hosts with clang (it relies on musttail and NEON)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND (CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$" OR CMAKE_OSX_ARCHITECTURES MATCHES "arm64"))
    set(VITA3K_CPU_INTERPRETER_SOURCES
        include/cpu/impl/interp_cpu.h
        src/interp/interp_core.h
        src/interp/interp_compile.h
        src/interp/interp_cond.h
        src/interp/interp_compiler.cpp
        src/interp/interp_engine.cpp
        src/interp/interp_ops_int.cpp
        src/interp/interp_ops_mem.cpp
        src/interp/interp_ops_vec.cpp
        src/interp/interp_ops_fp.cpp
        src/interp/interp_ops_rest.cpp
        src/interp/interp_cpu.cpp
    )
    target_sources(cpu PRIVATE ${VITA3K_CPU_INTERPRETER_SOURCES})
    target_compile_definitions(cpu PRIVATE VITA3K_HAS_CPU_INTERPRETER=1)
    option(VITA3K_DEFAULT_CPU_INTERPRETER "Run guest code on the interpreter unless told otherwise" OFF)
    if(VITA3K_DEFAULT_CPU_INTERPRETER)
        target_compile_definitions(cpu PRIVATE VITA3K_DEFAULT_CPU_INTERPRETER=1)
    endif()
    # Guest FP results must not change with host contraction or fast-math rewrites
    set_source_files_properties(
        src/interp/interp_compiler.cpp
        src/interp/interp_engine.cpp
        src/interp/interp_ops_int.cpp
        src/interp/interp_ops_mem.cpp
        src/interp/interp_ops_vec.cpp
        src/interp/interp_ops_fp.cpp
        src/interp/interp_ops_rest.cpp
        src/interp/interp_cpu.cpp
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fno-fast-math;-O3")
    # Scalar packed saturating ops must not become NEON ops that set FPSR.QC
    set_property(SOURCE src/interp/interp_ops_int.cpp APPEND PROPERTY COMPILE_OPTIONS "-fno-vectorize;-fno-slp-vectorize")
    target_link_libraries(cpu PRIVATE Boost::boost)
endif()

# iOS JIT (from Tsubomi): the CPU code drives oaknut's prepared JIT region pool.
# oaknut only exists when dynarmic builds its arm64 backend.
if(VITA3K_PLATFORM_IOS AND TARGET merry::oaknut)
    target_link_libraries(cpu PRIVATE merry::oaknut)
endif()
