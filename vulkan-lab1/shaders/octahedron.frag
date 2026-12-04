#version 450

// GPU уже смешал цвета вершин для данного участка треугольника.
layout(location = 0) in vec3 vertex_color;
layout(location = 0) out vec4 outColor;

void main() {
    // Альфа 1: непрозрачный цвет. Проверка глубины решит, виден ли этот участок.
    outColor = vec4(vertex_color, 1.0);
}
