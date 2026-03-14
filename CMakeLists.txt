cmake_minimum_required(VERSION 3.16)
project(lob_research VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Aggressive optimization for production
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG -flto")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -fsanitize=address,undefined -DDEBUG")

# Header-only library target
add_library(lob_core INTERFACE)
target_include_directories(lob_core INTERFACE ${CMAKE_SOURCE_DIR}/include)

# Main research executable
add_executable(lob_research src/main.cpp)
target_link_libraries(lob_research PRIVATE lob_core)

# Test executable
add_executable(lob_tests tests/test_main.cpp)
target_link_libraries(lob_tests PRIVATE lob_core)
