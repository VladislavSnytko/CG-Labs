#version 450

// Location 0 получает x/y/z одной вершины из общего vertex buffer.
layout(location = 0) in vec3 inPosition;
layout(location = 0) out vec3 vertex_color;

// Set 0, binding 0 выбирают буфер текущей фигуры через подключённый descriptor set.
// std140 совпадает с TransformUniforms в C++: смещения 0, 64, 128, 192.
layout(set = 0, binding = 0, std140, column_major) uniform TransformParameters {
    mat4 model;
    mat4 view;
    mat4 projection;
    vec4 color;
} parameters;

void main() {
    // Локальные координаты [-1,1] переводим в RGB [0,1] и тонируем цветом фигуры.
    // GPU плавно смешает эти цвета внутри треугольника для фрагментного шейдера.
    vertex_color = clamp(0.5 * inPosition + vec3(0.5), 0.0, 1.0) * parameters.color.rgb;
    // Справа налево: изменить фигуру, учесть наблюдателя, применить проекцию.
    // w=1 позволяет матрице перемещения сдвигать точку; исходный буфер не меняем.
    gl_Position = parameters.projection * parameters.view * parameters.model
        * vec4(inPosition, 1.0);
}
