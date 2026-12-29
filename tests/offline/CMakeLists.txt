# The air-gapped CUDA image has no Python interpreter. Register the actual C++ tests
# here without depending on the Python/pytest and real-checkpoint suite.
include(../cmake/InfernixTests.cmake)
set(qwen4 "${PROJECT_SOURCE_DIR}/tests/models/qwen4_exp")
foreach(name IN ITEMS expert_cache host_expert_tier host_tier ngram_hash lora_binding
        expert_activations ngram_volume vision_window vision_rg16 ngram_volume_ssd_cache ple_directory pair_width
        call_plan rope_positions memory_plan speculative fast_paths)
  infernix_add_test(infernix_qwen4_exp_${name}_test
    SOURCES "${qwen4}/test_${name}.cpp"
    LIBRARIES infernix_model_runtime infernix_model_loading infernix::json
    NEEDS_SOURCE_DIR)
endforeach()
# Rendezvous at the POSIX call boundary to prove that a slow read cannot
# serialize a production shard group. No interposition in either product.
target_compile_definitions(infernix_qwen4_exp_ngram_volume_ssd_cache_test PRIVATE ASTRA_WRAP_PREAD)
target_link_options(infernix_qwen4_exp_ngram_volume_ssd_cache_test PRIVATE "LINKER:--wrap=pread")
add_test(NAME astra_clock_footprint COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/clock_footprint.sh"
    $<TARGET_FILE:infernix_qwen4_exp_ngram_volume_ssd_cache_test>)
foreach(name IN ITEMS scheduler context_cost prefix_cache_index draft_length kv_capacity)
  infernix_add_test(infernix_${name}_test
    SOURCES "../runtime/test_${name}.cpp"
    LIBRARIES infernix_runtime_support infernix::json)
endforeach()
foreach(name IN ITEMS openai_schema openai_responses decide_schema anthropic_schema tool_search serve_options)
  infernix_add_test(infernix_${name}_test SOURCES "../test_${name}.cpp"
                    LIBRARIES infernix_serve NEEDS_SOURCE_DIR)
endforeach()
infernix_add_test(infernix_read_only_file_test SOURCES ../test_read_only_file.cpp LIBRARIES infernix_core)
infernix_add_test(infernix_direct_read_queue_test SOURCES ../test_direct_read_queue.cpp LIBRARIES infernix_core)
infernix_add_test(astra_lane_state SOURCES test_lane_state.cpp LIBRARIES infernix_core)
infernix_add_test(astra_gdn_control_host SOURCES test_gdn_control_host.cpp LIBRARIES infernix_core)
infernix_op_oracle_options(astra_gdn_control_host)
set_tests_properties(astra_gdn_control_host PROPERTIES ENVIRONMENT "INFERNIX_SSD_ONLY_WEIGHTS=1")
infernix_add_test(gemini_wave11_host SOURCES test_wave11_host.cpp LIBRARIES infernix_core)
set_tests_properties(gemini_wave11_host PROPERTIES ENVIRONMENT "INFERNIX_SSD_ONLY_WEIGHTS=1")
infernix_add_test(opus_wave12_host SOURCES test_wave12_host.cpp LIBRARIES infernix_core)
set_tests_properties(opus_wave12_host PROPERTIES ENVIRONMENT "INFERNIX_SSD_ONLY_WEIGHTS=1")
infernix_add_test(astra_qsa_map_host SOURCES test_qsa_map_host.cpp LIBRARIES infernix_core)
set_tests_properties(astra_qsa_map_host PROPERTIES ENVIRONMENT "INFERNIX_SSD_ONLY_WEIGHTS=1")
add_test(NAME astra_qsa_general_host COMMAND astra_qsa_map_host --general)
set_tests_properties(astra_qsa_general_host PROPERTIES ENVIRONMENT "INFERNIX_SSD_ONLY_WEIGHTS=0")
infernix_add_test(astra_vision_fusion_host SOURCES test_vision_fusion_host.cpp
    ../../src/ops/wrapper/add_bias.cpp LIBRARIES infernix_core)
add_executable(astra_profile test_profile.cpp)
infernix_test_includes(astra_profile)
target_link_libraries(astra_profile PRIVATE infernix_serve infernix_engine infernix_model_runtime infernix_core infernix::json)
add_test(NAME astra_profile COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/profile.sh" $<TARGET_FILE:astra_profile>)
set_tests_properties(astra_profile PROPERTIES ENVIRONMENT "INFERNIX_SSD_ONLY_WEIGHTS=1;INFERNIX_TMP_NO_UNIVER_TREES=1")
infernix_add_test(astra_vision_file SOURCES test_vision_file.cpp
  LIBRARIES infernix_model_runtime infernix::json ARGS --file)
infernix_add_test(astra_stock_aio SOURCES test_stock_aio.cpp LIBRARIES infernix_core)
set_tests_properties(astra_vision_file astra_stock_aio PROPERTIES ENVIRONMENT "INFERNIX_SSD_ONLY_WEIGHTS=1")
get_property(host_checks DIRECTORY PROPERTY TESTS)
set_tests_properties(${host_checks} PROPERTIES LABELS "host" TIMEOUT 180)
# Compile the real CUDA oracles for the later device run. The offline suite
# contains only executable host contracts and has no skip codes or GPU probes.
add_executable(astra_ple ../ops/op_family.cpp ../ops/test_ple.cpp ../ops/test_candidate_selector.cpp
    ../ops/test_gated_delta_net.cpp ../ops/test_gated_delta_net_replay_record_conv.cpp ../ops/test_offloaded_moe_layer.cu
    ../ops/linear/linear_test_common.cpp ../ops/linear/test_resident_moe.cpp
    ../ops/linear_pair/linear_pair_test_common.cpp ../ops/linear_pair/test_q8_a16.cpp
    ../ops/linear_swiglu/linear_swiglu_test_common.cpp ../ops/linear_swiglu/test_q8_a16.cpp
    ../ops/test_speculative_round.cpp test_gdn_pair.cpp test_tap_norm.cpp
    ../ops/test_context_kv_materialize.cpp ../ops/ring_footprint.cu ../ops/test_qsa.cpp test_qsa_map.cpp
    ../ops/test_vq_attention.cu ../ops/test_add_bias.cpp ../ops/test_rope.cpp test_packed_device.cpp)
infernix_test_includes(astra_ple)
target_link_libraries(astra_ple PRIVATE infernix_ops)
infernix_op_oracle_options(astra_ple)
add_executable(astra_arena test_workspace.cpp)
infernix_test_includes(astra_arena)
target_link_libraries(astra_arena PRIVATE infernix_model_runtime)
get_property(offline_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
add_custom_target(astra_checks DEPENDS ${offline_targets})
