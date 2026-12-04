#pragma once
#include "graphics_internal.hpp"

namespace application {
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
