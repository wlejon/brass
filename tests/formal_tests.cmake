# Standalone formal verification & solver test executables.

function(brass_add_formal_test name src)
    add_executable(${name} ${src} ${ARGN})
    target_compile_definitions(${name} PRIVATE BRASS_STANDALONE_TEST)
    target_link_libraries(${name} PRIVATE brass)
    target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/harness" "${BRASS_INCLUDE_DIR}")
endfunction()

brass_add_formal_test(test_fp_loop_equiv unit/test_fp_loop_equiv.cpp)
brass_add_formal_test(test_smt_equiv unit/test_smt_equiv.cpp unit/test_bv_solver_oracle.cpp)
brass_add_formal_test(test_bv_solver_upgrade unit/test_bv_solver_upgrade.cpp)
target_include_directories(test_bv_solver_upgrade PRIVATE "${CMAKE_SOURCE_DIR}/src")

brass_add_formal_test(test_formal_proof_core unit/test_formal_proof_core.cpp)
brass_add_formal_test(test_formal_vc_and_raw_bv unit/test_formal_vc_and_raw_bv.cpp)
brass_add_formal_test(test_formal_fp_bitblast unit/test_formal_fp_bitblast.cpp)
target_include_directories(test_formal_fp_bitblast PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_sources(brass_unit_tests PRIVATE unit/test_formal_fp_bitblast.cpp)
set_source_files_properties(unit/test_formal_fp_bitblast.cpp PROPERTIES
    INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/src"
)
brass_add_formal_test(test_formal_mir_and_bitblast unit/test_formal_mir_and_bitblast.cpp)
brass_add_formal_test(test_formal_backend_and_lrat_text unit/test_formal_backend_and_lrat_text.cpp)
brass_add_formal_test(test_formal_lowering_soundness unit/test_formal_lowering_soundness.cpp)
brass_add_formal_test(test_formal_pipeline_tv unit/test_formal_pipeline_tv.cpp)
brass_add_formal_test(test_formal_regalloc_stackmap_deopt unit/test_formal_regalloc_stackmap_deopt.cpp)
brass_add_formal_test(test_formal_deopt_and_stackmap_certs unit/test_formal_deopt_and_stackmap_certs.cpp)
brass_add_formal_test(test_formal_simd_and_slp_tv unit/test_formal_simd_and_slp_tv.cpp)
target_sources(brass_unit_tests PRIVATE unit/test_formal_simd_and_slp_tv.cpp)
brass_add_formal_test(test_formal_regalloc_and_arm64_tv unit/test_formal_regalloc_and_arm64_tv.cpp)
brass_add_formal_test(test_formal_mc_and_bytecode_tv unit/test_formal_mc_and_bytecode_tv.cpp)
target_include_directories(test_formal_mc_and_bytecode_tv PRIVATE "${CMAKE_SOURCE_DIR}/src")

brass_add_formal_test(test_gc_protocol_model unit/test_gc_protocol_model.cpp)
brass_add_formal_test(test_bv_fp_icp unit/test_bv_fp_icp.cpp)
brass_add_formal_test(test_bv_theories_egraph_simplex unit/test_bv_theories_egraph_simplex.cpp)
brass_add_formal_test(test_x64_isel_equiv unit/test_x64_isel_equiv.cpp)
brass_add_formal_test(test_arm64_isel_equiv unit/test_arm64_isel_equiv.cpp)
brass_add_formal_test(test_verifier_certs unit/test_verifier_certs.cpp)
brass_add_formal_test(test_smt_guard_elim unit/test_smt_guard_elim.cpp)
brass_add_formal_test(test_arm64_lir_equiv test_arm64_lir_equiv.cpp)

if(BRASS_BUILD_TOOLS)
    target_sources(brass_unit_tests PRIVATE unit/test_formal_tcb_and_encoder_conformance.cpp)
    set_source_files_properties(unit/test_formal_tcb_and_encoder_conformance.cpp PROPERTIES
        INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/src"
        COMPILE_DEFINITIONS "BRASS_LRAT_CHECK_PATH=\"$<TARGET_FILE:brass-lrat-check>\";BRASS_OPT_PATH=\"$<TARGET_FILE:brass-opt>\""
    )
    add_dependencies(brass_unit_tests brass-lrat-check brass-opt)

    brass_add_formal_test(test_formal_tcb_and_encoder_conformance unit/test_formal_tcb_and_encoder_conformance.cpp)
    target_include_directories(test_formal_tcb_and_encoder_conformance PRIVATE "${CMAKE_SOURCE_DIR}/src")
    add_dependencies(test_formal_tcb_and_encoder_conformance brass-lrat-check brass-opt)

    set_source_files_properties(unit/test_formal_pipeline_tv.cpp PROPERTIES
        COMPILE_DEFINITIONS "BRASS_LRAT_CHECK_PATH=\"$<TARGET_FILE:brass-lrat-check>\";BRASS_OPT_PATH=\"$<TARGET_FILE:brass-opt>\""
    )
    add_dependencies(test_formal_pipeline_tv brass-lrat-check brass-opt)
endif()
