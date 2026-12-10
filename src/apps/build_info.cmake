# build_info.cmake — writes classical_spin_build_info.h (git describe, commit,
# compiler, build type and flags) for spin_solver's run_info.txt and its
# `--support` answer. Runs at every build;
# configure_file only touches the header when its content changes, so an
# unchanged checkout does not trigger a rebuild.
#
# Inputs (-D): SOURCE_DIR, OUTPUT, TEMPLATE, CLASSICAL_SPIN_CXX_COMPILER,
#              CLASSICAL_SPIN_BUILD_TYPE, CLASSICAL_SPIN_CXX_FLAGS
set(CLASSICAL_SPIN_GIT_DESCRIBE "unknown")
set(CLASSICAL_SPIN_GIT_COMMIT "unknown")
find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
        WORKING_DIRECTORY ${SOURCE_DIR}
        OUTPUT_VARIABLE _commit
        RESULT_VARIABLE _commit_status
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    if(_commit_status EQUAL 0 AND NOT _commit STREQUAL "")
        set(CLASSICAL_SPIN_GIT_COMMIT "${_commit}")
    endif()
    execute_process(
        COMMAND ${GIT_EXECUTABLE} describe --always --dirty --tags
        WORKING_DIRECTORY ${SOURCE_DIR}
        OUTPUT_VARIABLE _describe
        RESULT_VARIABLE _status
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    if(_status EQUAL 0 AND NOT _describe STREQUAL "")
        set(CLASSICAL_SPIN_GIT_DESCRIBE "${_describe}")
    endif()
endif()
string(REPLACE "\"" "\\\"" CLASSICAL_SPIN_CXX_FLAGS "${CLASSICAL_SPIN_CXX_FLAGS}")
configure_file(${TEMPLATE} ${OUTPUT} @ONLY)
