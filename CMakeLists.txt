cmake_minimum_required(VERSION 3.22)
project(CG-Labs LANGUAGES C CXX)

# cmake --preset lab1 && cmake --build --preset lab1
# Lab 2, 3 and 4 use the corresponding lab2, lab3 and lab4 presets.
set(LAB "1" CACHE STRING "Laboratory to build (1, 2, 3 or 4)")
set_property(CACHE LAB PROPERTY STRINGS 1 2 3 4)
if(NOT LAB MATCHES "^[1-4]$")
    message(FATAL_ERROR "LAB must be one of 1, 2, 3 or 4")
endif()

add_subdirectory("vulkan-lab${LAB}")
