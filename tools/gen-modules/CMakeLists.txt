if(NOT ANDROID AND NOT IOS AND NOT TVOS)
    add_executable(gen-modules gen-modules.cpp)
    target_link_libraries(gen-modules PRIVATE yaml-cpp)
endif()
