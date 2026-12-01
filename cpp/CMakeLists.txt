cmake_minimum_required(VERSION 3.16)
project(vhe_runtime CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(VHE_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(VHE_WERROR "Treat warnings as errors" ON)

# -ffp-contract=off: no fused multiply-add, so the int8 requantisation matches the NumPy reference bit for bit on every target
add_compile_options(-Wall -Wextra -Wpedantic -Wconversion -Wshadow -ffp-contract=off -fno-fast-math)
if(VHE_WERROR)
  add_compile_options(-Werror)
endif()
if(VHE_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(vhe_runtime src/runtime.cpp)
target_include_directories(vhe_runtime PUBLIC include)

add_executable(vhe_score tools/vhe_score.cpp)
target_link_libraries(vhe_score vhe_runtime)
add_executable(vhe_bench tools/vhe_bench.cpp)
target_link_libraries(vhe_bench vhe_runtime)

enable_testing()
add_executable(test_runtime tests/test_runtime.cpp)
target_link_libraries(test_runtime vhe_runtime)
target_compile_definitions(test_runtime PRIVATE VHE_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../models")
add_test(NAME runtime COMMAND test_runtime)
if(CMAKE_CROSSCOMPILING AND CMAKE_CROSSCOMPILING_EMULATOR)
  set_tests_properties(runtime PROPERTIES ENVIRONMENT "QEMU_LD_PREFIX=/usr/aarch64-linux-gnu")
endif()
