#pragma once
#include "graphics_internal.hpp"

namespace application {
// Геометрия, два uniform buffer с наборами дескрипторов и общий пайплайн.
bool initialize();
// Дождаться GPU и освободить ресурсы до удаления context шаблона.
void shutdown();
// Обработать интерфейс и продвинуть отдельные часы каждой включённой анимации.
void update(double time);
// Обновить матрицы и записать два рисования. Вызывать только после prepare().
bool render(const graphics::internal::FrameData& fd);
}
