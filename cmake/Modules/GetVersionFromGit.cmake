# GetVersionFromGit.cmake
# Standalone script to retrieve versioning information: the version is the fixed value of the version file in the
# source tree; Git or .git_archival.txt gives the commit hash only.
# Customizable for any project by setting variables before including this file.

# Configurable variables:
#   - VERSION_FILE: Path to the version file (default: "${CMAKE_SOURCE_DIR}/VERSION.txt").
#   - ARCHIVAL_FILE: Path to .git_archival.txt (default: "${CMAKE_SOURCE_DIR}/.git_archival.txt").
#   - COMMIT_HASH_KEY: Key for commit hash in .git_archival.txt (default: "commit: ").

# Version file format: <OpenMC base version>+d1sf.<D1S-F version>, e.g. 0.15.3+d1sf.1.0.1

set(VERSION_FILE "${CMAKE_SOURCE_DIR}/VERSION.txt" CACHE STRING "Path to the version file")
set(ARCHIVAL_FILE "${CMAKE_SOURCE_DIR}/.git_archival.txt" CACHE STRING "Path to .git_archival.txt")
set(COMMIT_HASH_KEY "commit: " CACHE STRING "Key for commit hash in .git_archival.txt")

# Read the fixed version
if(EXISTS "${VERSION_FILE}")
    file(STRINGS "${VERSION_FILE}" VERSION_STRING LIMIT_COUNT 1)
else()
    message(FATAL_ERROR "Version file ${VERSION_FILE} is not available.")
endif()
if(VERSION_STRING MATCHES "^([0-9]+)\\.([0-9]+)\\.([0-9]+)\\+d1sf\\.([0-9]+\\.[0-9]+\\.[0-9]+)$")
    set(VERSION_MAJOR "${CMAKE_MATCH_1}")
    set(VERSION_MINOR "${CMAKE_MATCH_2}")
    set(VERSION_PATCH "${CMAKE_MATCH_3}")
    set(D1SF_VERSION "${CMAKE_MATCH_4}")
else()
    message(FATAL_ERROR "Invalid version format in ${VERSION_FILE}: ${VERSION_STRING}")
endif()

# Find Git
find_package(Git)

# Retrieve the commit hash from Git or from the archival file
if(EXISTS "${CMAKE_SOURCE_DIR}/.git" AND GIT_FOUND)
    message(STATUS "Using git for the commit hash")
    execute_process(
        COMMAND git rev-parse HEAD
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE COMMIT_HASH
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
else()
    message(STATUS "Using archival file for the commit hash: ${ARCHIVAL_FILE}")
    if(EXISTS "${ARCHIVAL_FILE}")
        file(READ "${ARCHIVAL_FILE}" ARCHIVAL_CONTENT)
        string(REGEX MATCH "${COMMIT_HASH_KEY}([a-f0-9]+)" COMMIT_HASH "${ARCHIVAL_CONTENT}")
        if(COMMIT_HASH MATCHES "${COMMIT_HASH_KEY}([a-f0-9]+)")
            set(COMMIT_HASH "${CMAKE_MATCH_1}")
        else()
            message(FATAL_ERROR "Could not extract commit hash from ${ARCHIVAL_FILE}")
        endif()
    else()
        message(FATAL_ERROR "Neither git nor ${ARCHIVAL_FILE} is available for the commit hash.")
    endif()
endif()

# Export variables
set(OPENMC_VERSION_MAJOR "${VERSION_MAJOR}")
set(OPENMC_VERSION_MINOR "${VERSION_MINOR}")
set(OPENMC_VERSION_PATCH "${VERSION_PATCH}")
set(OPENMC_VERSION "${VERSION_MAJOR}.${VERSION_MINOR}.${VERSION_PATCH}")
set(OPENMC_COMMIT_HASH "${COMMIT_HASH}")
set(OPENMC_DEV_STATE "false")
set(OPENMC_COMMIT_COUNT "")
message(STATUS "D1S-F version: ${D1SF_VERSION}")
