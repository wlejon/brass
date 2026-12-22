# Tools CMakeLists.txt

add_executable(brass-opt
    brass-opt/main.cpp
    brass-opt/native_fault.cpp
    brass-opt/opt_actions.cpp
    brass-opt/opt_cli.cpp
    brass-opt/opt_pipeline.cpp
    brass-opt/opt_reports.cpp
)

target_include_directories(brass-opt
    PRIVATE
        ${BRASS_INCLUDE_DIR}
)

target_link_libraries(brass-opt
    PRIVATE
        brass
)

add_executable(brass-fuzz
    brass-fuzz/main.cpp
)

target_include_directories(brass-fuzz
    PRIVATE
        ${BRASS_INCLUDE_DIR}
)

target_link_libraries(brass-fuzz
    PRIVATE
        brass
)

# MSVC deprecates sscanf (C4996), an error under /WX.
if(MSVC)
    target_compile_definitions(brass-fuzz PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

add_executable(brass-superopt
    brass-superopt/main.cpp
)

target_include_directories(brass-superopt
    PRIVATE
        ${BRASS_INCLUDE_DIR}
)

target_link_libraries(brass-superopt
    PRIVATE
        brass
)

add_executable(brass-lrat-check
    brass-lrat-check/main.c
    brass-lrat-check/bundle.c
)
set_target_properties(brass-lrat-check PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
)
if(MSVC)
    target_compile_options(brass-lrat-check PRIVATE /W4 /WX /D_CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(brass-lrat-check PRIVATE -Wall -Wextra -Wpedantic -Werror -Wconversion)
endif()

if(APPLE)
    add_custom_command(TARGET brass-lrat-check POST_BUILD
        COMMAND codesign -s - -f $<TARGET_FILE:brass-lrat-check>
        COMMENT "Ad-hoc code signing brass-lrat-check"
    )
    add_custom_command(TARGET brass-opt POST_BUILD
        COMMAND codesign -s - -f $<TARGET_FILE:brass-opt>
        COMMENT "Ad-hoc code signing brass-opt"
    )
    add_custom_command(TARGET brass-fuzz POST_BUILD
        COMMAND codesign -s - -f $<TARGET_FILE:brass-fuzz>
        COMMENT "Ad-hoc code signing brass-fuzz"
    )
    add_custom_command(TARGET brass-superopt POST_BUILD
        COMMAND codesign -s - -f $<TARGET_FILE:brass-superopt>
        COMMENT "Ad-hoc code signing brass-superopt"
    )
endif()

if(BRASS_INSTALL)
    install(TARGETS brass-opt brass-fuzz brass-superopt brass-lrat-check
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()
