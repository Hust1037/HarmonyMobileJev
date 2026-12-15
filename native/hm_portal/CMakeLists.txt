cmake_minimum_required(VERSION 3.16)
project(hm_portal LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(HM_PORTAL_ENABLE_SYSTEM_SA "Enable Tier-2 OpenHarmony System SA backend (requires OHOS InnerAPI headers)" OFF)
option(HM_PORTAL_STATIC_LIBCXX "Statically link libstdc++ for portable device binary" OFF)
option(HM_PORTAL_BUILD_TESTS "Build C++ unit smoke tests" ON)

add_library(hm_portal_core STATIC
    src/tree_pruner.cpp
    src/bundle_catalog.cpp
    src/backend_uitest.cpp
    src/backend_system_sa.cpp
    src/http_server.cpp
)

target_include_directories(hm_portal_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

find_package(Threads REQUIRED)
target_link_libraries(hm_portal_core PUBLIC Threads::Threads)

if(HM_PORTAL_ENABLE_SYSTEM_SA)
    target_compile_definitions(hm_portal_core PUBLIC HM_PORTAL_ENABLE_SYSTEM_SA=1)
endif()

add_executable(hm_portal src/main.cpp)
target_link_libraries(hm_portal PRIVATE hm_portal_core)

if(HM_PORTAL_STATIC_LIBCXX)
    target_link_options(hm_portal PRIVATE -static-libstdc++ -static-libgcc)
endif()

if(HM_PORTAL_BUILD_TESTS)
    enable_testing()
    add_executable(hm_portal_test tests/cpp_smoke_test.cpp)
    target_link_libraries(hm_portal_test PRIVATE hm_portal_core)
    add_test(NAME hm_portal_test COMMAND hm_portal_test)
endif()
