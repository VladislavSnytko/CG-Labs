#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 worldNormal;
layout(location = 2) out vec2 textureUV;
layout(location = 3) out vec4 shadowPosition;

// set 0 — общие данные сцены. Блок совпадает с SceneUniforms
layout(set = 0, binding = 0, std140) uniform SceneParameters {
    mat4 viewProjection;
    mat4 shadowProjection;
    vec4 cameraPosition;
    vec4 ambientColorIntensity;
    vec4 lightDirection;
    vec4 lightColorIntensity;
    uvec4 countsAndOptions;
    uvec4 shadowOptions;
} scene;

// set 1 — данные именно той модели, которая сейчас рисуется. Блок совпадает с ModelUniforms
layout(set = 1, binding = 0, std140) uniform ModelParameters {
    mat4 model;
    mat4 normalMatrix;
    vec4 albedo;
    vec4 specularColor; // цвет и сила блика
    float shininess; // параметр резкости блика
    float emissiveIntensity;
} object;

void main() {
    vec4 world = object.model * vec4(inPosition, 1.0);
    worldPosition = world.xyz;

    worldNormal = normalize(mat3(object.normalMatrix) * inNormal);
    // UV описывают место на текстуре, поэтому матрицей модели их не преобразуем.
    textureUV = inUV;
    shadowPosition = scene.shadowProjection * world;
    gl_Position = scene.viewProjection * world;
}
