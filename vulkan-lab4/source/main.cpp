#include <cstdint>
#include <cstdlib>

#include <iostream>
#include <charconv>
#include <string_view>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <imgui.h>
#include <backends/imgui_impl_glfw.h>

#include "graphics_internal.hpp"
#include "application.hpp"

namespace {

constexpr int32_t default_window_width = 1440;
constexpr int32_t default_window_height = 900;

constexpr char default_window_title[] = "CG Lab 4 - Shadow Mapping";

GLFWwindow* glfw_window;

}

// Окно и общую графику создаём один раз; update/render выполняем в цикле.
int main(int argc, char** argv) {

    uint32_t frame_limit = 0;
    uint32_t rendered_frames = 0;
    application::DemoOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--frames" && i + 1 < argc) {
            const std::string_view value(argv[++i]);
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), frame_limit);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || frame_limit == 0) {
                std::cerr << "--frames requires a positive integer\n";
                return EXIT_FAILURE;
            }
        } else if (arg == "--no-shadows") { options.shadows_enabled = false;
        } else if (arg == "--shadow-debug") { options.show_visibility = true;
        } else if (arg == "--vertical-light") { options.vertical_light = true;
        } else if (arg == "--zero-light") { options.zero_light = true;
        } else if (arg == "--small-coverage") { options.small_coverage = true;
        } else if (arg == "--no-bias") { options.no_bias = true;
        } else {
            std::cerr << "Usage: vulkan-lab4 [--frames N] [--no-shadows] [--shadow-debug]\n"
                "  [--vertical-light] [--zero-light] [--small-coverage] [--no-bias]\n";
            return EXIT_FAILURE;
        }
    }
    application::configureDemo(options);

	int status = EXIT_SUCCESS;
	double previous_frame_time = 0.0;

	if (!glfwInit()) {
		std::cerr << "Failed to initialize GLFW\n";
		return EXIT_FAILURE;
	}

	glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);

	glfw_window = glfwCreateWindow(default_window_width, default_window_height,
	                               default_window_title, nullptr, nullptr);
	if (glfw_window == nullptr) {
		status = EXIT_FAILURE;
		goto err_null_window;
	}

	glfwSetFramebufferSizeCallback(glfw_window, [](GLFWwindow*, int width, int height){
		if (width == 0 || height == 0) {
			return;
		}

		graphics::internal::resize(width, height);
	});

	if (ImGui::CreateContext() == nullptr) {
		std::cerr << "Failed to create ImGUI context\n";
		status = EXIT_FAILURE;
		goto err_imgui_init;
	}

	if (!ImGui_ImplGlfw_InitForVulkan(glfw_window, true)) {
		std::cerr << "Failed to initialize ImGUI GLFW backend for Vulkan renderer\n";
		status = EXIT_FAILURE;
		goto err_imgui_glfw_init;
	}

	if (!graphics::internal::initialize(glfw_window)) {
		std::cerr << "Failed to initialize graphics\n";
		status = EXIT_FAILURE;
		goto err_graphics_init;
	}

	if (!application::initialize()) {
		std::cerr << "Failed to initialize application\n";
		status = EXIT_FAILURE;
		goto err_application_init;
	}

	previous_frame_time = glfwGetTime();
	while (!glfwWindowShouldClose(glfw_window)) {

		const double time = glfwGetTime();
		const double delta_seconds = time - previous_frame_time;
		previous_frame_time = time;

		glfwPollEvents();

		if (glfwWindowShouldClose(glfw_window)) {
			break;
		}
		int framebuffer_width = 0;
		int framebuffer_height = 0;
		glfwGetFramebufferSize(glfw_window, &framebuffer_width, &framebuffer_height);
		// При сворачивании не рисуем в нулевую/недоступную область окна.
		if (glfwGetWindowAttrib(glfw_window, GLFW_ICONIFIED) ||
			framebuffer_width <= 0 || framebuffer_height <= 0) {
			// Освобождаем захваченную мышь; внутри processInput эта ветка
			// завершается до обращения к ImGui, чей кадр ещё не начат.
			application::processInput(glfw_window, 0.0);
			glfwWaitEventsTimeout(0.1);
			continue;
		}

		ImGui_ImplGlfw_NewFrame();

		ImGui::NewFrame();

		application::update(time);

		ImGui::Render();
		// После обработки панели знаем, занят ли ввод её полем. Меняем камеру
		// до render(): новая матрица попадёт в буфер уже для текущей картинки.
		application::processInput(glfw_window, delta_seconds);

		graphics::internal::FrameData fd = graphics::internal::prepare();

		if (fd.retry) {
			glfwWaitEventsTimeout(0.01);
			continue;
		}

		if (!application::render(fd)) {
			status = EXIT_FAILURE;
			break;
		}

		graphics::internal::submitAndPresent();
        ++rendered_frames;
        if (frame_limit > 0 && rendered_frames >= frame_limit) {
            glfwSetWindowShouldClose(glfw_window, GLFW_TRUE);
        }
	}
    std::cout << "Rendered frames: " << rendered_frames << '\n';
	application::shutdown();
err_application_init:

	graphics::internal::shutdown();
err_graphics_init:

	ImGui_ImplGlfw_Shutdown();
err_imgui_glfw_init:
	ImGui::DestroyContext();
err_imgui_init:
	glfwDestroyWindow(glfw_window);
err_null_window:
	glfwTerminate();

	return status;
}
