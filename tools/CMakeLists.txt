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

if(APPLE)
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
    install(TARGETS brass-opt brass-fuzz brass-superopt
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()
