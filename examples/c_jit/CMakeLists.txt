cmake_minimum_required(VERSION 3.20)
project(brass_c_jit_example C)

find_package(brass CONFIG REQUIRED)

add_executable(c_jit main.c)
set_target_properties(c_jit PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
if(TARGET brass::shared)
    target_link_libraries(c_jit PRIVATE brass::shared)
else()
    target_link_libraries(c_jit PRIVATE brass::brass)
endif()
