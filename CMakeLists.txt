cmake_minimum_required(VERSION 3.16)
project(vectorforge CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# the library: brute force, HNSW and IVF
add_library(vf src/vector_store.cpp src/hnsw.cpp src/ivf.cpp)
target_include_directories(vf PUBLIC include)
target_compile_options(vf PUBLIC -Wall -Wextra -march=native)
find_package(Threads REQUIRED)
target_link_libraries(vf PUBLIC Threads::Threads)

# benchmarks and demo
foreach(name bench_all bench_params bench_threads)
  add_executable(${name} bench/${name}.cpp)
  target_link_libraries(${name} vf)
endforeach()
add_executable(search_server app/search_server.cpp)
target_link_libraries(search_server vf)

# tests: run with  ctest --test-dir build
enable_testing()
foreach(name test_basic test_distance test_bulk test_save_load test_delete test_parallel)
  add_executable(${name} tests/${name}.cpp)
  target_link_libraries(${name} vf)
  add_test(NAME ${name} COMMAND ${name})
endforeach()
