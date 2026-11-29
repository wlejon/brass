cmake_minimum_required(VERSION 3.20)
project(brass_cpp_jit_example CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(brass CONFIG REQUIRED)

add_executable(cpp_jit main.cpp)
target_link_libraries(cpp_jit PRIVATE brass::brass)
