#version 450

layout(location = 0) in vec3 inPosition;

// Те же блоки и смещения, что в основных шейдерах и C++.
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

layout(set = 1, binding = 0, std140) uniform ModelParameters {
    mat4 model;
    mat4 normalMatrix;
    vec4 albedo;
    vec4 specularColor;
    float shininess;
    float emissiveIntensity;
} object;

void main() {
    gl_Position = scene.shadowProjection * object.model * vec4(inPosition, 1.0);
}
