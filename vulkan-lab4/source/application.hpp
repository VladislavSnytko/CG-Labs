#pragma once
#include "graphics_internal.hpp"

namespace application {
struct DemoOptions {
    bool shadows_enabled = true;
    bool show_visibility = false;
    bool vertical_light = false;
    bool zero_light = false;
    bool small_coverage = false;
    bool no_bias = false;
};
void configureDemo(const DemoOptions& options);
// Сначала готовим геометрию, затем отдельные наборы сцены и моделей, затем pipeline.
bool initialize();
void shutdown();
// Интерфейс меняет CPU-настройки; перенос в GPU-память будет после prepare().
void update(double time);
// GLFW читает кнопки окна; меняем ту же камеру, которую редактирует панель ImGui.
// delta_seconds — время между кадрами, а не время с запуска программы.
void processInput(GLFWwindow* window, double delta_seconds);
bool render(const graphics::internal::FrameData& fd);
}
