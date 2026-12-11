set(TEST_NAMES
  test_distribution
  test_file_utils
  test_tally
  test_interpolate
  test_math
  test_mcpl_stat_sum
  test_mesh
  # Add additional unit test files here
)

foreach(test ${TEST_NAMES})
  add_executable(${test} ${test}.cpp)
  target_link_libraries(${test} Catch2::Catch2WithMain libopenmc)
  add_test(NAME ${test} COMMAND ${test} WORKING_DIRECTORY ${UNIT_TEST_BIN_OUTPUT_DIR})
endforeach()

# D1S-F Method F Catch2 unit test.
#
# Registered ONLY when -DOPENMC_D1SF_METHOD_F=ON so that the D1SF-OFF and
# MD-only build variants neither compile nor link the FissionParentFilter
# test executable — preserving the D1SF-OFF and Method D binary
# invariants. The OPENMC_D1SF_METHOD_F compile definition is applied
# directory-wide by the top-level CMakeLists.txt `add_compile_definitions`
# (L62) for the libopenmc build; we re-assert it on the test target
# explicitly so the `#ifdef OPENMC_D1SF_METHOD_F` guard inside
# test_fission_parent_filter.cpp is unambiguously defined for this TU.
#
# Additive only — the existing TEST_NAMES loop above is untouched.
if(OPENMC_D1SF_METHOD_F)
  add_executable(test_fission_parent_filter test_fission_parent_filter.cpp)
  target_compile_definitions(test_fission_parent_filter PRIVATE OPENMC_D1SF_METHOD_F)
  target_link_libraries(test_fission_parent_filter Catch2::Catch2WithMain libopenmc)
  add_test(NAME test_fission_parent_filter COMMAND test_fission_parent_filter
    WORKING_DIRECTORY ${UNIT_TEST_BIN_OUTPUT_DIR})
endif()
