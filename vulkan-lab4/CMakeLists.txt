cmake_minimum_required(VERSION 3.22)
project(vulkan-lab4 LANGUAGES C CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
include(FetchContent)

find_package(Vulkan REQUIRED)
find_program(GLSLC NAMES glslc
	HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
	REQUIRED
)

FetchContent_Declare(glfw
	GIT_REPOSITORY https://github.com/glfw/glfw.git
	GIT_TAG 3.5.1
)
FetchContent_Declare(vk-bootstrap
	GIT_REPOSITORY https://github.com/charles-lunarg/vk-bootstrap.git
	GIT_TAG v1.4.321
)
FetchContent_Declare(VulkanMemoryAllocator
	GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
	GIT_TAG v3.4.0
)
FetchContent_Declare(imgui
	GIT_REPOSITORY https://github.com/ocornut/imgui.git
	GIT_TAG v1.92.9
)
FetchContent_Declare(glm
	GIT_REPOSITORY https://github.com/g-truc/glm.git
	GIT_TAG 1.0.1
	GIT_SHALLOW TRUE
)

# Собираем библиотеки без их демонстраций, тестов и документации.
set(GLFW_LIBRARY_TYPE STATIC)
set(GLFW_BUILD_EXAMPLES OFF)
set(GLFW_BUILD_TESTS OFF)
set(GLFW_BUILD_DOCS OFF)
set(GLM_BUILD_LIBRARY OFF CACHE BOOL "" FORCE)
set(GLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLM_BUILD_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(glfw vk-bootstrap VulkanMemoryAllocator imgui glm)

add_executable(${PROJECT_NAME}
	source/main.cpp
	source/graphics_internal.cpp
	source/application.cpp
)
target_compile_features(${PROJECT_NAME} PRIVATE cxx_std_20)
if(MSVC)
	target_compile_options(${PROJECT_NAME} PRIVATE /W4)
else()
	target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
endif()

target_link_libraries(${PROJECT_NAME} PRIVATE
	glfw
	glm::glm
	Vulkan::Vulkan
	vk-bootstrap::vk-bootstrap
	GPUOpen::VulkanMemoryAllocator
)

# У ImGui нет готовой CMake-цели: включаем её исходники в наше приложение.
target_include_directories(${PROJECT_NAME} PRIVATE "${imgui_SOURCE_DIR}")
target_sources(${PROJECT_NAME} PRIVATE
	${imgui_SOURCE_DIR}/imgui.cpp
	${imgui_SOURCE_DIR}/imgui_draw.cpp
	${imgui_SOURCE_DIR}/imgui_tables.cpp
	${imgui_SOURCE_DIR}/imgui_widgets.cpp
	${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
	${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
)

# С++-код загружает SPIR-V из этой папки; glslc создаёт файлы перед сборкой приложения.
set(SHADER_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
target_compile_definitions(${PROJECT_NAME} PRIVATE SHADER_DIRECTORY="${SHADER_DIRECTORY}")
set(SHADER_BINARIES)
foreach(SHADER IN ITEMS octahedron.vert octahedron.frag shadow.vert)
	set(SOURCE "${SHADER_DIRECTORY}/${SHADER}")
	set(BINARY "${SOURCE}.spv")
	add_custom_command(
		OUTPUT "${BINARY}"
		COMMAND "${GLSLC}" "${SOURCE}" -o "${BINARY}"
		DEPENDS "${SOURCE}"
		COMMENT "Compiling ${SHADER}"
		VERBATIM
	)
	list(APPEND SHADER_BINARIES "${BINARY}")
endforeach()
add_custom_target(shaders DEPENDS ${SHADER_BINARIES})
add_dependencies(${PROJECT_NAME} shaders)
