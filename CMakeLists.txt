cmake_minimum_required(VERSION 3.16)
project(vectorforge CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(vf src/vector_store.cpp src/hnsw.cpp src/ivf.cpp)
target_include_directories(vf PUBLIC include)
target_compile_options(vf PUBLIC -Wall -Wextra -march=native)

add_executable(vectorforge src/main.cpp)
target_link_libraries(vectorforge vf)

add_executable(bench_bf bench/bench_bruteforce.cpp)
target_link_libraries(bench_bf vf)

add_executable(bench_hnsw bench/bench_hnsw.cpp)
target_link_libraries(bench_hnsw vf)

add_executable(bench_ivf bench/bench_ivf.cpp)
target_link_libraries(bench_ivf vf)

add_executable(bench_all bench/bench_all.cpp)
target_link_libraries(bench_all vf)

add_executable(test_save_load tests/test_save_load.cpp)
target_link_libraries(test_save_load vf)

add_executable(test_bulk tests/test_bulk.cpp)
target_link_libraries(test_bulk vf)

add_executable(search_server app/search_server.cpp)
target_link_libraries(search_server vf)
add_executable(test_basic tests/test_basic.cpp)
target_link_libraries(test_basic vf)

add_executable(bench_params bench/bench_params.cpp)
target_link_libraries(bench_params vf)

add_executable(test_distance tests/test_distance.cpp)
target_link_libraries(test_distance vf)
