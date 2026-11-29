cmake_minimum_required(VERSION 3.20)
project(brass_c_mir_patch_example C)

find_package(brass CONFIG REQUIRED)

add_executable(c_mir_patch main.c)
set_target_properties(c_mir_patch PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
if(TARGET brass::shared)
    target_link_libraries(c_mir_patch PRIVATE brass::shared)
else()
    target_link_libraries(c_mir_patch PRIVATE brass::brass)
endif()
