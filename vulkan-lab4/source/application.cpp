#include "application.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <glm/glm.hpp>
#include <glm/ext/matrix_clip_space.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>

// stb_image содержит и объявления, и реализацию: включаем реализацию только в одном .cpp.
#define STB_IMAGE_IMPLEMENTATION
#include "third_party/stb_image.h"

namespace application {
namespace {

// =========================================
// 1. Настройки CPU: что пользователь хочет видеть.
// Это НЕ память Vulkan: GPU не читает эти структуры напрямую.
// update() меняет их, а render() позднее готовит из них пакеты для шейдеров.
struct CameraState {
    glm::vec3 position{3.0f, 2.5f, 6.0f};
    float yaw_degrees = -116.565f;
    float pitch_degrees = -20.44f;
    float field_of_view = 55.0f;
};
struct SceneState {
    CameraState camera;
    glm::vec3 ambient_color{1.0f};
    float ambient_intensity = 0.12f;
    // Направление, В КОТОРОМ летят лучи
    glm::vec3 light_direction{-0.5f, -1.0f, -0.8f};
    glm::vec3 light_color{1.0f};
    float light_intensity = 1.1f;
    bool show_normals = false;
    bool show_uv = false;
    bool disable_lighting = false; // Для проверки свечения: исходные настройки ламп сохраняются.
};

struct ShadowState {
    bool enabled = true;
    bool show_visibility = false;
    float coverage = 10.0f; // Полная ширина и высота квадратного охвата в мировых единицах.
    float constant_bias = 1.25f;
    float slope_bias = 1.75f;
};
ShadowState shadows;
constexpr uint32_t shadow_map_size = 2048;

struct PointLightState {
    glm::vec3 position{0.0f, 1.5f, 2.0f};
    glm::vec3 color{1.0f};
    float intensity = 1.5f;
};

struct SpotLightState {
    glm::vec3 position{0.0f, 1.5f, 2.5f};
    glm::vec3 direction{0.0f, -1.5f, -2.5f};
    glm::vec3 color{1.0f};
    float intensity = 1.5f;
    float inner_angle_degrees = 15.0f;
    float outer_angle_degrees = 30.0f;
};
struct ObjectState {
    glm::vec3 position{0.0f};
    glm::vec3 rotation_degrees{20.0f, 25.0f, 0.0f};
    glm::vec3 scale{0.70f};
    // Множитель цвета текстуры: белый сохраняет её исходные цвета.
    glm::vec3 albedo{1.0f};
    glm::vec3 specular_color{0.8f};
    float shininess = 32.0f; // Больше степень — уже и резче блик.
    int texture_index = 0; // Выбор материала на CPU; в ModelUniforms его не передаём.
    bool animated_sampling = false;
    float effect_speed = 1.0f;
    float emissive_intensity = 0.0f;
};
constexpr uint32_t object_count = 3;
SceneState scene;
// Это состояние управления мышью.
struct CameraControls {
    bool looking = false;
    bool right_button_was_down = false;
    double cursor_x = 0.0;
    double cursor_y = 0.0;
};
CameraControls camera_controls;
std::array<ObjectState, object_count> object_states{{
    { .position = glm::vec3(-0.85f, 0.0f, 0.0f) },
    { .position = glm::vec3( 0.85f, 0.0f, 0.0f), .texture_index = 1 },
    { .position = glm::vec3(0.0f, -1.05f, 0.0f), .rotation_degrees = glm::vec3(0.0f),
      .scale = glm::vec3(4.5f, 1.0f, 4.5f), .albedo = glm::vec3(0.8f, 0.78f, 0.72f),
      .specular_color = glm::vec3(0.08f), .texture_index = 3 },
}};
int selected_object = 0;

// Маленький пакет для текущего draw. Флаг — uint32_t, чтобы совпадать с GLSL uint.
struct SamplingPush {
    float time;
    float speed;
    uint32_t enabled;
};
static_assert(sizeof(SamplingPush) == 12);
float animation_time = 0.0f;

std::vector<PointLightState> point_lights;
size_t selected_point_light = 0;
std::vector<SpotLightState> spot_lights;
size_t selected_spot_light = 0;

struct SceneUniforms {
    alignas(16) glm::mat4 view_projection;
    alignas(16) glm::mat4 shadow_projection;
    alignas(16) glm::vec4 camera_position;
    alignas(16) glm::vec4 ambient_color_intensity;
    alignas(16) glm::vec4 light_direction;
    alignas(16) glm::vec4 light_color_intensity;
    alignas(16) glm::uvec4 counts_and_options;
    alignas(16) glm::uvec4 shadow_options; // x: учитывать тень, y: показать видимость солнца.
};
static_assert(sizeof(SceneUniforms) == 224);
struct ModelUniforms {
    alignas(16) glm::mat4 model;
    alignas(16) glm::mat4 normal_matrix;
    alignas(16) glm::vec4 albedo;
    alignas(16) glm::vec4 specular_color;
    // После двух float компилятор оставит ещё 8 байт в конце.
    float shininess;
    float emissive_intensity;
};
static_assert(offsetof(ModelUniforms, emissive_intensity) == 164);
// Два независимых массива: точечные лампы в binding 1, прожекторы в binding 2.
struct PointLightGpu {
    glm::vec4 position_intensity;
    glm::vec4 color;
};
struct SpotLightGpu {
    glm::vec4 position_intensity;
    glm::vec4 color;
    glm::vec4 direction_inner_cos;
    glm::vec4 outer_cos;
};

// 3. Геометрия
struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 uv; // Место на изображении, соответствующее этой вершине.
};
struct Geometry {
    std::array<Vertex, 28> vertices;
    std::array<uint16_t, 30> indices;
};
Geometry createOctahedron() {
    const std::array<glm::vec3, 6> positions{{
        {0, 1, 0}, {0, -1, 0}, {1, 0, 0},
        {0, 0, 1}, {-1, 0, 0}, {0, 0, -1},
    }};
    const std::array<uint16_t, 24> corners{{
        0,2,3, 0,3,4, 0,4,5, 0,5,2,
        1,3,2, 1,4,3, 1,5,4, 1,2,5,
    }};
    // Каждая грань берёт один и тот же треугольный участок будущей текстуры.
    // UV принадлежат углам грани: у общей 3D-точки на соседних гранях они могут различаться.
    const std::array<glm::vec2, 3> face_uvs{{
        {0.5f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f},
    }};
    Geometry result{};
    for (size_t i = 0; i < corners.size(); i += 3) {
        const glm::vec3 a = positions[corners[i]];
        const glm::vec3 b = positions[corners[i + 1]];
        const glm::vec3 c = positions[corners[i + 2]];
        // b-a и c-a — стрелки вдоль двух сторон. cross даёт перпендикуляр.
        // normalize оставляет направление, делая длину равной 1.
        glm::vec3 normal = glm::normalize(glm::cross(b - a, c - a)); // cross - век произведение
        const glm::vec3 center = (a + b + c) / 3.0f;
        // Центр фигуры в начале координат: наружная нормаль смотрит от него.
        // Если dot отрицателен, стрелка оказалась внутрь — разворачиваем её.
        if (glm::dot(normal, center) < 0.0f) {
            normal = -normal;
        }
        for (size_t corner = 0; corner < 3; ++corner) {
            result.vertices[i + corner] = {
                positions[corners[i + corner]], normal, face_uvs[corner],
            };
            result.indices[i + corner] = static_cast<uint16_t>(i + corner);
        }
    }
    // Пол использует тот же буфер, но отдельные индексы и свою матрицу модели.
    result.vertices[24] = {{-1, 0, -1}, {0, 1, 0}, {0, 0}};
    result.vertices[25] = {{ 1, 0, -1}, {0, 1, 0}, {6, 0}};
    result.vertices[26] = {{ 1, 0,  1}, {0, 1, 0}, {6, 6}};
    result.vertices[27] = {{-1, 0,  1}, {0, 1, 0}, {0, 6}};
    const std::array<uint16_t, 6> floor_indices{{24, 26, 25, 24, 27, 26}};
    std::copy(floor_indices.begin(), floor_indices.end(), result.indices.begin() + 24);
    return result;
}
const Geometry geometry = createOctahedron();
struct MeshRange { uint32_t first_index; uint32_t index_count; };
constexpr std::array<MeshRange, object_count> mesh_ranges{{{0, 24}, {0, 24}, {24, 6}}};

// Декодированные пиксели пока живут только в RAM. Это ещё не ресурс Vulkan.
// Каждая запись владеет своим массивом; освобождаем его в shutdown().
struct ImagePixels {
    int width = 0;
    int height = 0;
    stbi_uc* pixels = nullptr;
};
constexpr uint32_t texture_count = 4;
constexpr uint32_t image_count = 9;
constexpr uint32_t black_image_index = 5;
const std::array<const char*, image_count> texture_files{{
    "uv-grid.png", "checker.png", "stripes.png",
    "uv-grid-specular.png", "checker-specular.png", "black.png",
    "uv-grid-emissive.png", "stripes-emissive.png",
    "floor.png",
}};
const std::array<const char*, texture_count> texture_names{{
    "UV grid", "Checker", "Stripes", "Floor tiles",
}};
constexpr std::array<uint32_t, texture_count> albedo_image_indices{{0, 1, 2, 8}};
// Третий материал не имеет specular-карты: используется общая чёрная 1x1.
std::array<uint32_t, texture_count> specular_image_indices{{3, 4, black_image_index, black_image_index}};
// У Checker нет emissive-карты: та же чёрная текстура означает отсутствие свечения.
std::array<uint32_t, texture_count> emissive_image_indices{{6, black_image_index, 7, black_image_index}};
std::array<ImagePixels, image_count> loaded_images{};

bool loadImage(const char* filename, ImagePixels& image_pixels, bool optional = false) {
    // Путь от папки шейдеров не зависит от того, из какой папки запущен executable.
    const std::string path = std::string(SHADER_DIRECTORY) + "/../assets/" + filename;
    image_pixels.pixels = stbi_load(path.c_str(),
        &image_pixels.width, &image_pixels.height, nullptr, STBI_rgb_alpha);
    if (image_pixels.pixels == nullptr) {
        std::cerr << (optional ? "Optional image unavailable: " : "Failed to load image: ")
            << path << "\nReason: "
            << stbi_failure_reason() << '\n';
        return false;
    }
    std::cout << "Loaded image [" << filename << "]: " << image_pixels.width << " x "
        << image_pixels.height << " (RGBA8)" << std::endl;
    return true;
}

// handles позволяют обращаться к созданным объектам
struct Buffer {
    VkBuffer handle = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
};
// GPU-ресурс и его память отделены от CPU-массивов loaded_images.
struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
};
std::array<Texture, image_count> loaded_textures{};
Buffer vertex_buffer, index_buffer, scene_buffer, point_buffer, spot_buffer;
Buffer model_buffer;
VkDeviceSize model_stride = 0; // Шаг между записями моделей с учётом требований GPU.
std::array<Buffer, image_count> texture_staging_buffers{};
Buffer geometry_staging_buffer;
// Временные объекты загрузки также храним для очистки при ошибке инициализации.
VkCommandPool static_upload_pool = VK_NULL_HANDLE;
VkFence static_upload_fence = VK_NULL_HANDLE;
size_t point_buffer_capacity = 0;
size_t spot_buffer_capacity = 0;
VkDeviceSize max_storage_buffer_range = 0;
VkDescriptorSetLayout scene_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout model_set_layout = VK_NULL_HANDLE;
VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;
// На каждую текстуру свой набор, но все наборы ссылаются на один model_buffer.
std::array<VkDescriptorSet, texture_count> material_descriptor_sets{};
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline graphics_pipeline = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;
Texture shadow_texture;
VkFormat shadow_format = VK_FORMAT_UNDEFINED;
bool shadow_initialized = false;

void destroyBuffer(Buffer& buffer) {
    if (buffer.handle != VK_NULL_HANDLE) {
        auto& context = graphics::internal::context;
        vmaDestroyBuffer(context.allocator, buffer.handle, buffer.allocation);
        buffer = {};
    }
}
void destroyTexture(Texture& texture) {
    auto& context = graphics::internal::context;
    if (texture.sampler != VK_NULL_HANDLE) {
        vkDestroySampler(context.device, texture.sampler, nullptr);
    }
    // View ссылается на image: сначала убираем view, затем image вместе с памятью.
    if (texture.view != VK_NULL_HANDLE) {
        vkDestroyImageView(context.device, texture.view, nullptr);
    }
    if (texture.image != VK_NULL_HANDLE) {
        vmaDestroyImage(context.allocator, texture.image, texture.allocation);
    }
    texture = {};
}

bool createShadowResources() {
    auto& context = graphics::internal::context;
    VkFormatProperties properties{};
    const VkFormat candidates[] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM};
    const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
        | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    for (VkFormat candidate : candidates) {
        vkGetPhysicalDeviceFormatProperties(context.physical_device, candidate, &properties);
        if ((properties.optimalTilingFeatures & required) == required) {
            shadow_format = candidate;
            break;
        }
    }
    VkPhysicalDeviceProperties device_properties{};
    vkGetPhysicalDeviceProperties(context.physical_device, &device_properties);
    if (shadow_format == VK_FORMAT_UNDEFINED
        || device_properties.limits.maxImageDimension2D < shadow_map_size) {
        std::cerr << "No supported sampled depth image for shadow mapping\n";
        return false;
    }
    const VkImageCreateInfo image = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = shadow_format,
        .extent = {shadow_map_size, shadow_map_size, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    const VmaAllocationCreateInfo memory = {
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    };
    if (vmaCreateImage(context.allocator, &image, &memory, &shadow_texture.image,
            &shadow_texture.allocation, nullptr) != VK_SUCCESS) {
        return false;
    }
    const VkImageViewCreateInfo view = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = shadow_texture.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = shadow_format,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
    };
    if (vkCreateImageView(context.device, &view, nullptr, &shadow_texture.view) != VK_SUCCESS) {
        return false;
    }
    const VkFilter filter = (properties.optimalTilingFeatures
        & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    const VkSamplerCreateInfo sampler = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = filter,
        .minFilter = filter,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .compareEnable = VK_TRUE,
        .compareOp = VK_COMPARE_OP_LESS,
        .minLod = 0.0f,
        .maxLod = 0.0f,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
    };
    if (vkCreateSampler(context.device, &sampler, nullptr, &shadow_texture.sampler) != VK_SUCCESS) {
        return false;
    }
    std::cout << "Shadow map: " << shadow_map_size << " x " << shadow_map_size
        << ", depth format " << shadow_format << ", comparison LESS, dynamic rendering\n";
    return true;
}
bool copyToBuffer(const Buffer& buffer, const void* data, VkDeviceSize size,
        VkDeviceSize offset = 0) {
    if (vmaCopyMemoryToAllocation(graphics::internal::context.allocator, data,
            buffer.allocation, offset, size) != VK_SUCCESS) {
        std::cerr << "Failed to upload buffer data\n";
        return false;
    }
    return true;
}
bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
        const void* data, Buffer& buffer) {
    auto& context = graphics::internal::context;
    const VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    const VmaAllocationCreateInfo memory = {
        .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
            | VMA_ALLOCATION_CREATE_MAPPED_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO,
    };
    if (vmaCreateBuffer(context.allocator, &info, &memory,
            &buffer.handle, &buffer.allocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create buffer\n";
        return false;
    }
    if (data && !copyToBuffer(buffer, data, size)) {
        destroyBuffer(buffer);
        return false;
    }
    return true;
}

bool createDeviceBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& buffer) {
    auto& context = graphics::internal::context;
    const VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    // CPU сюда напрямую не пишет: данные перенесёт GPU из staging-буфера.
    const VmaAllocationCreateInfo memory = {
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    };
    if (vmaCreateBuffer(context.allocator, &info, &memory,
            &buffer.handle, &buffer.allocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create device-local buffer\n";
        return false;
    }
    return true;
}

bool createGeometryBuffers() {
    const VkDeviceSize vertex_bytes = sizeof(geometry.vertices);
    const VkDeviceSize index_bytes = sizeof(geometry.indices);
    // В одном временном буфере вершины идут первыми, индексы — сразу за ними.
    if (!createDeviceBuffer(vertex_bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer)
        || !createDeviceBuffer(index_bytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer)
        || !createBuffer(vertex_bytes + index_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            nullptr, geometry_staging_buffer)
        || !copyToBuffer(geometry_staging_buffer, geometry.vertices.data(), vertex_bytes)
        || !copyToBuffer(geometry_staging_buffer, geometry.indices.data(), index_bytes,
            vertex_bytes)) {
        return false;
    }
    std::cout << "Prepared geometry staging buffer: vertices " << vertex_bytes
        << " bytes, indices " << index_bytes << " bytes" << std::endl;
    return true;
}

bool createTextureStagingBuffer(const ImagePixels& image_pixels, Buffer& texture_staging_buffer) {
    // Размер плотно упакованных пикселей, а не PNG-файла или GPU allocation.
    const VkDeviceSize pixel_bytes = static_cast<VkDeviceSize>(image_pixels.width)
        * image_pixels.height * STBI_rgb_alpha;
    // createBuffer выделяет доступную CPU память и копирует в неё переданные data.
    // TRANSFER_SRC разрешает GPU позднее читать этот буфер как источник копирования.
    if (!createBuffer(pixel_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            image_pixels.pixels, texture_staging_buffer)) {
        return false;
    }
    std::cout << "Prepared texture staging buffer: " << pixel_bytes
        << " bytes" << std::endl;
    return true;
}

void destroyUploadResources() {
    auto& context = graphics::internal::context;
    if (static_upload_fence != VK_NULL_HANDLE) {
        vkDestroyFence(context.device, static_upload_fence, nullptr);
        static_upload_fence = VK_NULL_HANDLE;
    }
    if (static_upload_pool != VK_NULL_HANDLE) {
        // Удаление пула освобождает выделенный из него command buffer.
        vkDestroyCommandPool(context.device, static_upload_pool, nullptr);
        static_upload_pool = VK_NULL_HANDLE;
    }
}

bool uploadStaticResources() {
    auto& context = graphics::internal::context;
    // Временный пул для команд, которые отправим в графическую очередь.
    const VkCommandPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = context.graphics_queue_index,
    };
    if (vkCreateCommandPool(context.device, &pool_info, nullptr,
            &static_upload_pool) != VK_SUCCESS) {
        std::cerr << "Failed to create static upload command pool\n";
        return false;
    }
    // Выделяем из пула один буфер со списком операций для GPU.
    VkCommandBuffer command = VK_NULL_HANDLE;
    const VkCommandBufferAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = static_upload_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (vkAllocateCommandBuffers(context.device, &allocate_info, &command) != VK_SUCCESS) {
        std::cerr << "Failed to allocate static upload command buffer\n";
        return false;
    }
    // Начинаем запись: GPU выполнит команды только после vkQueueSubmit.
    const VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(command, &begin_info) != VK_SUCCESS) {
        std::cerr << "Failed to begin static upload commands\n";
        return false;
    }
    // Все картинки загружаем одной отправкой команд.
    for (uint32_t i = 0; i < image_count; ++i) {
        if (loaded_images[i].pixels == nullptr) {
            continue; // Отсутствующая необязательная карта заменена чёрной.
        }
        const auto& image_pixels = loaded_images[i];
        const auto& texture = loaded_textures[i];
        const auto& texture_staging_buffer = texture_staging_buffers[i];
        // Первая команда: подготовить новое изображение к записи копированием.
        VkImageMemoryBarrier barrier = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = texture.image,
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        };
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

        // Копируем всю картинку: источник с начала буфера, цель — mip 0 и слой 0.
        const VkBufferImageCopy region = {
            .bufferOffset = 0,
            .bufferRowLength = 0,   // Ноль: строки упакованы по ширине imageExtent.
            .bufferImageHeight = 0,
            .imageSubresource = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
            .imageOffset = {0, 0, 0},
            .imageExtent = {static_cast<uint32_t>(image_pixels.width),
                static_cast<uint32_t>(image_pixels.height), 1},
        };
        // Записываем перенос пикселей из staging-буфера в GPU-изображение.
        vkCmdCopyBufferToImage(command, texture_staging_buffer.handle,
            texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        // Первый барьер уже записан. Меняем CPU-описание для записи второго барьера.
        // Делаем результат копирования доступным для чтения фрагментным шейдером.
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

    }

    // Тот же список команд переносит геометрию в два device-local буфера.
    VkBufferCopy buffer_copy = {
        .srcOffset = 0,
        .dstOffset = 0,
        .size = sizeof(geometry.vertices),
    };
    vkCmdCopyBuffer(command, geometry_staging_buffer.handle, vertex_buffer.handle,
        1, &buffer_copy);
    buffer_copy.srcOffset = sizeof(geometry.vertices);
    buffer_copy.size = sizeof(geometry.indices);
    vkCmdCopyBuffer(command, geometry_staging_buffer.handle, index_buffer.handle,
        1, &buffer_copy);

    // После transfer-записи делаем данные доступными стадии чтения вершин и индексов.
    const VkBufferMemoryBarrier geometry_barriers[] = {
        {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = vertex_buffer.handle,
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        },
        {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_INDEX_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = index_buffer.handle,
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        },
    };
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, nullptr, 2, geometry_barriers, 0, nullptr);
    // Завершаем запись списка операций.
    if (vkEndCommandBuffer(command) != VK_SUCCESS) {
        std::cerr << "Failed to end static upload commands\n";
        return false;
    }
    // Fence получит сигнал, когда GPU завершит отправленную работу.
    const VkFenceCreateInfo fence_info = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    };
    if (vkCreateFence(context.device, &fence_info, nullptr,
            &static_upload_fence) != VK_SUCCESS) {
        std::cerr << "Failed to create static upload fence\n";
        return false;
    }
    // Отправляем записанный буфер команд на выполнение.
    const VkSubmitInfo submit_info = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &command,
    };
    if (vkQueueSubmit(context.graphics_queue, 1, &submit_info,
            static_upload_fence) != VK_SUCCESS) {
        std::cerr << "Failed to submit static upload\n";
        return false;
    }
    // До сигнала fence staging-буфер и команды должны оставаться живыми.
    // CPU ждёт завершения загрузки, прежде чем освобождать временные ресурсы.
    if (vkWaitForFences(context.device, 1, &static_upload_fence,
            VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        std::cerr << "Failed to wait for static upload\n";
        return false;
    }
    // GPU закончил: временные команды и источники данных больше не нужны.
    destroyUploadResources();
    for (auto& staging : texture_staging_buffers) {
        destroyBuffer(staging);
    }
    destroyBuffer(geometry_staging_buffer);
    std::cout << "Uploaded texture and device-local geometry to GPU; staging buffers freed"
        << std::endl;
    return true;
}

bool createTextureImage(const ImagePixels& image_pixels, Texture& texture) {
    auto& context = graphics::internal::context;
    const VkImageCreateInfo image_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = {static_cast<uint32_t>(image_pixels.width),
            static_cast<uint32_t>(image_pixels.height), 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        // Позже GPU скопирует сюда пиксели, затем шейдер будет читать изображение.
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    const VmaAllocationCreateInfo memory_info = {
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    };
    // VMA создаёт VkImage, выделяет подходящую память и связывает их.
    if (vmaCreateImage(context.allocator, &image_info, &memory_info,
            &texture.image, &texture.allocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create GPU image\n";
        return false;
    }
    const VkImageViewCreateInfo view_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = texture.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = image_info.format,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    if (vkCreateImageView(context.device, &view_info, nullptr,
            &texture.view) != VK_SUCCESS) {
        std::cerr << "Failed to create image view\n";
        return false; // initialize() вызовет shutdown(), который освободит и image.
    }
    // Содержимое image пока не определено: пиксели сюда ещё не копировались.
    std::cout << "Created GPU image and view: " << image_pixels.width
        << " x " << image_pixels.height << " (upload pending)" << std::endl;
    return true;
}

bool createTextureSampler(Texture& texture) {
    auto& context = graphics::internal::context;
    const VkSamplerCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .minLod = 0.0f,
        .maxLod = 0.0f, // У изображения пока только mip-уровень 0.
    };
    if (vkCreateSampler(context.device, &info, nullptr,
            &texture.sampler) != VK_SUCCESS) {
        std::cerr << "Failed to create sampler\n";
        return false;
    }
    return true;
}

bool prepareTextures() {
    for (uint32_t i = 0; i < image_count; ++i) {
        const bool is_albedo = std::find(albedo_image_indices.begin(), albedo_image_indices.end(), i)
            != albedo_image_indices.end();
        const bool optional = !is_albedo && i != black_image_index;
        if (!loadImage(texture_files[i], loaded_images[i], optional)) {
            if (!optional) {
                return false;
            }
            for (auto& index : specular_image_indices) {
                if (index == i) {
                    index = black_image_index;
                }
            }
            for (auto& index : emissive_image_indices) {
                if (index == i) {
                    index = black_image_index;
                }
            }
            std::cout << "Using black 1x1 fallback for " << texture_files[i] << std::endl;
            continue;
        }
        if (!createTextureImage(loaded_images[i], loaded_textures[i])
            || !createTextureStagingBuffer(loaded_images[i], texture_staging_buffers[i])
            || !createTextureSampler(loaded_textures[i])) {
            return false;
        }
    }
    return true;
}

// 5. Общий scene set 0 и по одному model/material set 1 на каждую текстуру.
// Нужную запись модели в model_buffer выбираем динамическим смещением при draw.
bool createSetLayout(const VkDescriptorSetLayoutBinding* bindings, uint32_t count,
        VkDescriptorSetLayout& layout) {
    const VkDescriptorSetLayoutCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = count,
        .pBindings = bindings,
    };
    return vkCreateDescriptorSetLayout(graphics::internal::context.device,
        &info, nullptr, &layout) == VK_SUCCESS;
}
bool allocateSet(VkDescriptorSetLayout layout, VkDescriptorSet& set) {
    const VkDescriptorSetAllocateInfo info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &layout,
    };
    return vkAllocateDescriptorSets(graphics::internal::context.device, &info, &set)
        == VK_SUCCESS;
}
void writeBufferDescriptor(VkDescriptorSet set, uint32_t binding,
        VkDescriptorType type, const Buffer& buffer, VkDeviceSize range = VK_WHOLE_SIZE) {
    const VkDescriptorBufferInfo region = {
        .buffer = buffer.handle,
        .offset = 0,
        .range = range,
    };
    const VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set,
        .dstBinding = binding,
        .descriptorCount = 1,
        .descriptorType = type,
        .pBufferInfo = &region,
    };
    vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
}
void writeTextureDescriptor(VkDescriptorSet set, uint32_t binding, const Texture& texture) {
    // Дескриптор связывает уже загруженное изображение и правила его выборки.
    const VkDescriptorImageInfo image_info = {
        .sampler = texture.sampler,
        .imageView = texture.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set,
        .dstBinding = binding,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &image_info,
    };
    vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
}

bool createDescriptors() {
    auto& context = graphics::internal::context;
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(context.physical_device, &properties);
    max_storage_buffer_range = properties.limits.maxStorageBufferRange;
    const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
    // Округляем размер записи вверх до ближайшего допустимого смещения.
    model_stride = (sizeof(ModelUniforms) + alignment - 1) / alignment * alignment;
    // vkCmdBindDescriptorSets принимает динамические смещения как uint32_t.
    if (model_stride * (object_count - 1) > UINT32_MAX) {
        std::cerr << "Model dynamic offset exceeds uint32_t range\n";
        return false;
    }
    std::cout << "Dynamic model UBO: record " << sizeof(ModelUniforms)
        << " bytes, alignment " << alignment << ", stride " << model_stride
        << ", total " << model_stride * object_count << " bytes" << std::endl;
    // Камеру vertex использует для позиции; fragment — для расчёта блика.
    // Поэтому вход uniform buffer доступен обеим стадиям, а не только vertex.
    const VkShaderStageFlags both = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    const VkDescriptorSetLayoutBinding scene_bindings[] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          .descriptorCount = 1, .stageFlags = both },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
    };
    const VkDescriptorSetLayoutBinding model_bindings[] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
          .descriptorCount = 1, .stageFlags = both },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
    };
    if (!createSetLayout(scene_bindings, 4, scene_set_layout)
            || !createSetLayout(model_bindings, 4, model_set_layout)) {
        return false;
    }
    const VkDescriptorPoolSize sizes[] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 },
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, texture_count },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 },
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, texture_count * 3 + 1 },
    };
    const VkDescriptorPoolCreateInfo pool = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1 + texture_count,
        .poolSizeCount = 4,
        .pPoolSizes = sizes,
    };
    if (vkCreateDescriptorPool(context.device, &pool, nullptr, &descriptor_pool) != VK_SUCCESS) {
        return false;
    }
    if (!createBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            nullptr, scene_buffer)
        || !createBuffer(sizeof(PointLightGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            nullptr, point_buffer)
        || !createBuffer(sizeof(SpotLightGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            nullptr, spot_buffer)
        || !allocateSet(scene_set_layout, scene_descriptor_set)) {
        return false;
    }
    writeBufferDescriptor(scene_descriptor_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, scene_buffer);
    writeBufferDescriptor(scene_descriptor_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, point_buffer);
    writeBufferDescriptor(scene_descriptor_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, spot_buffer);
    const VkDescriptorImageInfo shadow_image = {
        .sampler = shadow_texture.sampler,
        .imageView = shadow_texture.view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
    };
    const VkWriteDescriptorSet shadow_write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = scene_descriptor_set,
        .dstBinding = 3,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &shadow_image,
    };
    vkUpdateDescriptorSets(context.device, 1, &shadow_write, 0, nullptr);
    point_buffer_capacity = 1;
    spot_buffer_capacity = 1;
    if (!createBuffer(model_stride * object_count, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            nullptr, model_buffer)) {
        return false;
    }
    for (uint32_t i = 0; i < texture_count; ++i) {
        if (!allocateSet(model_set_layout, material_descriptor_sets[i])) {
            return false;
        }
        // Общий UBO; отличается только текстура в binding 1.
        writeBufferDescriptor(material_descriptor_sets[i], 0,
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, model_buffer, sizeof(ModelUniforms));
        writeTextureDescriptor(material_descriptor_sets[i], 1, loaded_textures[albedo_image_indices[i]]);
        writeTextureDescriptor(material_descriptor_sets[i], 2,
            loaded_textures[specular_image_indices[i]]);
        writeTextureDescriptor(material_descriptor_sets[i], 3,
            loaded_textures[emissive_image_indices[i]]);
    }
    return true;
}

// Массив ламп
bool ensureStorageCapacity(Buffer& buffer, size_t& capacity, size_t count,
        VkDeviceSize item_size, uint32_t binding) {
    const size_t limit = static_cast<size_t>(max_storage_buffer_range / item_size);
    if (count > limit) {
        std::cerr << "Light array exceeds the GPU storage buffer limit\n";
        return false;
    }
    if (count <= capacity) {
        return true;
    }
    const size_t grown_capacity = std::min(limit, std::max(count, capacity * 2));
    Buffer replacement;
    if (!createBuffer(static_cast<VkDeviceSize>(grown_capacity) * item_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr, replacement)) {
        return false; // Старый буфер ещё существует; не потеряли его при ошибке.
    }
    writeBufferDescriptor(scene_descriptor_set, binding,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, replacement);
    destroyBuffer(buffer);
    buffer = replacement;
    capacity = grown_capacity;
    return true;
}
bool uploadPointLights() {
    if (!ensureStorageCapacity(point_buffer, point_buffer_capacity,
            point_lights.size(), sizeof(PointLightGpu), 1)) {
        return false;
    }
    std::vector<PointLightGpu> packed;
    packed.reserve(point_lights.size());
    for (const auto& light : point_lights) {
        packed.push_back({glm::vec4(light.position, scene.disable_lighting ? 0.0f : light.intensity),
            glm::vec4(light.color, 1.0f)});
    }
    return packed.empty() || copyToBuffer(point_buffer, packed.data(),
        static_cast<VkDeviceSize>(packed.size()) * sizeof(PointLightGpu));
}

// =========================================
// UI хранит понятные градусы, а GPU сравнивает направления через dot — косинус
// угла между ними. Поэтому градусы переводим в косинусы здесь, один раз на лампу,
// а не заставляем каждый фрагмент заново вычислять cos для тех же настроек.
bool uploadSpotLights() {
    if (!ensureStorageCapacity(spot_buffer, spot_buffer_capacity,
            spot_lights.size(), sizeof(SpotLightGpu), 2)) {
        return false;
    }
    std::vector<SpotLightGpu> packed;
    packed.reserve(spot_lights.size());
    for (const auto& light : spot_lights) {
        glm::vec3 direction = light.direction;
        if (glm::dot(direction, direction) < 0.000001f) {
            direction = glm::vec3(0, 0, -1); // Нулевую стрелку нельзя нормализовать.
        }
        // Наружный конус не может быть уже внутреннего. Проверяем не только
        // в UI, чтобы неверные значения не дошли до GPU при другом способе ввода.
        const float inner = std::clamp(light.inner_angle_degrees, 0.0f, 89.0f);
        const float outer = std::clamp(light.outer_angle_degrees, inner, 89.0f);
        packed.push_back({
            glm::vec4(light.position, scene.disable_lighting ? 0.0f : light.intensity),
            glm::vec4(light.color, 1.0f),
            glm::vec4(glm::normalize(direction), glm::cos(glm::radians(inner))),
            glm::vec4(glm::cos(glm::radians(outer)), 0, 0, 0),
        });
    }
    return packed.empty() || copyToBuffer(spot_buffer, packed.data(),
        static_cast<VkDeviceSize>(packed.size()) * sizeof(SpotLightGpu));
}

// =========================================
// 6. Математика CPU: желаемое состояние -> матрицы.
// view переводит сцену в координаты камеры; projection учитывает угол обзора.
glm::vec3 cameraForward(const CameraState& camera) {
    const float yaw = glm::radians(camera.yaw_degrees);
    const float pitch = glm::radians(camera.pitch_degrees);
    return glm::vec3(glm::cos(yaw) * glm::cos(pitch), glm::sin(pitch),
        glm::sin(yaw) * glm::cos(pitch));
}
uint32_t sceneViewportLeft() {
    return std::min(370u, graphics::internal::context.swapchain_extent.width / 3);
}
glm::mat4 createViewProjection() {
    const auto& camera = scene.camera;
    const auto extent = graphics::internal::context.swapchain_extent;
    const float aspect = extent.height > 0
        ? static_cast<float>(extent.width - sceneViewportLeft()) / static_cast<float>(extent.height) : 1.0f;
    const glm::mat4 view = glm::lookAtRH(camera.position,
        camera.position + cameraForward(camera), glm::vec3(0, 1, 0));
    glm::mat4 projection = glm::perspectiveRH_ZO(
        glm::radians(camera.field_of_view), aspect, 0.1f, 50.0f);
    // Наш viewport имеет положительную высоту: согласуем направление Y с Vulkan.
    projection[1][1] *= -1.0f;
    return projection * view;
}

glm::mat4 createShadowProjection(glm::vec3 direction) {
    direction = glm::normalize(direction);
    const glm::vec3 target(0.0f); // Фиксированный центр этой небольшой сцены.
    const glm::vec3 eye = target - direction * 12.0f;
    // У вертикального солнца обычный up параллелен направлению взгляда.
    const glm::vec3 up = std::abs(glm::dot(direction, glm::vec3(0, 1, 0))) > 0.98f
        ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
    const glm::mat4 view = glm::lookAtRH(eye, target, up);
    const float half = shadows.coverage * 0.5f;
    glm::mat4 projection = glm::orthoRH_ZO(-half, half, -half, half, 0.1f, 30.0f);
    projection[1][1] *= -1.0f;
    return projection * view;
}
glm::mat4 createModelMatrix(const ObjectState& state) {
    glm::mat4 model = glm::translate(glm::mat4(1.0f), state.position);
    model = glm::rotate(model, glm::radians(state.rotation_degrees.z), glm::vec3(0,0,1));
    model = glm::rotate(model, glm::radians(state.rotation_degrees.y), glm::vec3(0,1,0));
    model = glm::rotate(model, glm::radians(state.rotation_degrees.x), glm::vec3(1,0,0));
    // На точку действия идут справа налево: сначала масштаб, затем повороты, сдвиг.
    return glm::scale(model, state.scale);
}
bool uploadFrameData() {
    if (!uploadPointLights() || !uploadSpotLights()) {
        return false;
    }
    glm::vec3 direction = scene.light_direction;
    if (glm::dot(direction, direction) < 0.000001f) {
        direction = glm::vec3(0, -1, 0); // Нулевая стрелка не имеет направления.
    }
    const SceneUniforms common = {
        .view_projection = createViewProjection(),
        .shadow_projection = createShadowProjection(direction),
        .camera_position = glm::vec4(scene.camera.position, 1.0f),
        .ambient_color_intensity = glm::vec4(scene.ambient_color,
            scene.disable_lighting ? 0.0f : scene.ambient_intensity),
        .light_direction = glm::vec4(glm::normalize(direction), 0.0f),
        .light_color_intensity = glm::vec4(scene.light_color,
            scene.disable_lighting ? 0.0f : scene.light_intensity),
        .counts_and_options = glm::uvec4(static_cast<uint32_t>(point_lights.size()),
            static_cast<uint32_t>(spot_lights.size()), scene.show_normals ? 1 : 0,
            scene.show_uv ? 1 : 0),
        .shadow_options = glm::uvec4(shadows.enabled ? 1u : 0u,
            shadows.show_visibility ? 1u : 0u, 0u, 0u),
    };
    if (!copyToBuffer(scene_buffer, &common, sizeof(common))) {
        return false;
    }
    for (uint32_t i = 0; i < object_count; ++i) {
        const auto& state = object_states[i];
        const glm::mat4 model = createModelMatrix(state);
        const ModelUniforms individual = {
            .model = model,
            // Для НЕРАВНОМЕРНОГО масштаба обычное model * normal даст неверный наклон.
            // Обратная транспонированная матрица сохраняет перпендикуляр к грани.
            .normal_matrix = glm::transpose(glm::inverse(model)),
            .albedo = glm::vec4(state.albedo, 1.0f),
            .specular_color = glm::vec4(state.specular_color, 1.0f),
            .shininess = state.shininess,
            .emissive_intensity = state.emissive_intensity,
        };
        // CPU пишет туда же, откуда соответствующий draw будет читать на GPU.
        if (!copyToBuffer(model_buffer, &individual, sizeof(individual), i * model_stride)) {
            return false;
        }
    }
    return true;
}

// =========================================
// 7. Правила GPU: загружаем готовый SPIR-V и собираем pipeline.
// Базовые настройки глубины и прохода сохранены из рабочей первой лабораторной.
bool createShaderModule(const char* filename, VkShaderModule& shader_module) {
	const std::string path = std::string(SHADER_DIRECTORY) + "/" + filename;
	std::ifstream file(path, std::ios::ate | std::ios::binary);
	if (!file) {
		std::cerr << "Failed to open shader file: " << path << '\n';
		return false;
	}
	const std::streamsize file_size = file.tellg();
	if (file_size <= 0 || file_size % sizeof(uint32_t) != 0) {
		std::cerr << "Shader file has an invalid size: " << path << '\n';
		return false;
	}
	std::vector<uint32_t> code(static_cast<size_t>(file_size) / sizeof(uint32_t));
	file.seekg(0);
	// read принимает адрес байтов; reinterpret_cast не преобразует сам код SPIR-V.
	file.read(reinterpret_cast<char*>(code.data()), file_size);
	if (!file) {
		std::cerr << "Failed to read shader file: " << path << '\n';
		return false;
	}
	const VkShaderModuleCreateInfo shader_module_info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = static_cast<size_t>(file_size),
		.pCode = code.data(),
	};
	if (vkCreateShaderModule(graphics::internal::context.device, &shader_module_info,
							  nullptr, &shader_module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module from: " << path << '\n';
		return false;
	}
	return true;
}

bool createGraphicsPipeline() {
	auto& context = graphics::internal::context;
	VkShaderModule vertex_shader = VK_NULL_HANDLE;
	VkShaderModule fragment_shader = VK_NULL_HANDLE;
	if (!createShaderModule("octahedron.vert.spv", vertex_shader)) {
		return false;
	}
	if (!createShaderModule("octahedron.frag.spv", fragment_shader)) {
		vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		return false;
	}
	const VkPipelineShaderStageCreateInfo shader_stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertex_shader,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragment_shader,
			.pName = "main",
		},
	};
	// Stride — шаг до следующей точки; location/offset — вход и начало её координат.
	const VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};
	const VkVertexInputAttributeDescription attributes[] = {
        // Три атрибута одной вершины читаются из одного буфера (binding 0).
        { .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
          .offset = offsetof(Vertex, position) },
        { .location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
          .offset = offsetof(Vertex, normal) },
        { .location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,
          .offset = offsetof(Vertex, uv) },
    };
	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 3,
		.pVertexAttributeDescriptions = attributes,
	};
	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo multisampling = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};
	const VkPipelineColorBlendAttachmentState color_blend_attachment = {
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
						  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};
	const VkPipelineColorBlendStateCreateInfo color_blending = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &color_blend_attachment,
	};
	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};
	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};
	// GPU получает два разных входа: set 0 — общая сцена, set 1 — текущая модель.
    // Этот порядок обязан совпасть с layout(set=...) в обоих шейдерах.
    const VkDescriptorSetLayout layouts[] = { scene_set_layout, model_set_layout };
    const VkPushConstantRange sampling_range = {
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(SamplingPush),
    };
	const VkPipelineLayoutCreateInfo pipeline_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 2,
		.pSetLayouts = layouts,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &sampling_range,
	};
	if (vkCreatePipelineLayout(context.device, &pipeline_layout_info, nullptr,
							   &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan pipeline layout\n";
		vkDestroyShaderModule(context.device, fragment_shader, nullptr);
		vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		return false;
	}
	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = shader_stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisampling,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blending,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};
	const VkResult result = vkCreateGraphicsPipelines(
		context.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &graphics_pipeline);
	vkDestroyShaderModule(context.device, fragment_shader, nullptr);
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);
	if (result != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan graphics pipeline\n";
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
		pipeline_layout = VK_NULL_HANDLE;
		return false;
	}
	return true;
}

// Только vertex shader: растеризатор и depth test сами сохраняют ближайшую глубину.
bool createShadowPipeline() {
    auto& context = graphics::internal::context;
    VkShaderModule shader = VK_NULL_HANDLE;
    if (!createShaderModule("shadow.vert.spv", shader)) {
        return false;
    }
    const VkPipelineShaderStageCreateInfo stage = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT,
        .module = shader,
        .pName = "main",
    };
    const VkVertexInputBindingDescription binding = {0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription position = {
        0, 0, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(Vertex, position)),
    };
    const VkPipelineVertexInputStateCreateInfo vertex_input = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &binding,
        .vertexAttributeDescriptionCount = 1,
        .pVertexAttributeDescriptions = &position,
    };
    const VkPipelineInputAssemblyStateCreateInfo assembly = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    const VkPipelineViewportStateCreateInfo viewport = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };
    const VkPipelineRasterizationStateCreateInfo rasterization = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE, // Тонкий пол тоже должен записывать глубину.
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .depthBiasEnable = VK_TRUE,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo samples = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    const VkPipelineDepthStencilStateCreateInfo depth = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    const VkPipelineColorBlendStateCreateInfo blend = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 0,
    };
    const VkDynamicState states[] = {
        VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS,
    };
    const VkPipelineDynamicStateCreateInfo dynamic = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 3,
        .pDynamicStates = states,
    };
    const VkPipelineRenderingCreateInfo formats = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 0,
        .depthAttachmentFormat = shadow_format,
    };
    const VkGraphicsPipelineCreateInfo pipeline = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &formats,
        .stageCount = 1,
        .pStages = &stage,
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &assembly,
        .pViewportState = &viewport,
        .pRasterizationState = &rasterization,
        .pMultisampleState = &samples,
        .pDepthStencilState = &depth,
        .pColorBlendState = &blend,
        .pDynamicState = &dynamic,
        .layout = pipeline_layout,
        .renderPass = VK_NULL_HANDLE,
    };
    const VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE,
        1, &pipeline, nullptr, &shadow_pipeline);
    vkDestroyShaderModule(context.device, shader, nullptr);
    if (result != VK_SUCCESS) {
        std::cerr << "Failed to create dynamic shadow pipeline: " << result << '\n';
        return false;
    }
    return true;
}

void renderShadowMap(VkCommandBuffer command) {
    // В первом кадре данных ещё нет; далее изображение читалось fragment shader.
    const VkImageMemoryBarrier to_depth = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = shadow_initialized ? VkAccessFlags(VK_ACCESS_SHADER_READ_BIT) : VkAccessFlags(0),
        .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
            | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .oldLayout = shadow_initialized ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
            : VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = shadow_texture.image,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
    };
    const VkPipelineStageFlags depth_stages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
        | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    vkCmdPipelineBarrier(command, shadow_initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
        : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, depth_stages, 0, 0, nullptr, 0, nullptr, 1, &to_depth);
    const VkRenderingAttachmentInfo depth_attachment = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = shadow_texture.view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.depthStencil = {1.0f, 0}},
    };
    const VkRenderingInfo rendering = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {shadow_map_size, shadow_map_size}},
        .layerCount = 1,
        .colorAttachmentCount = 0,
        .pDepthAttachment = &depth_attachment,
    };
    vkCmdBeginRendering(command, &rendering);
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
    const VkViewport viewport = {0, 0, float(shadow_map_size), float(shadow_map_size), 0, 1};
    const VkRect2D scissor = {{0, 0}, {shadow_map_size, shadow_map_size}};
    vkCmdSetViewport(command, 0, 1, &viewport);
    vkCmdSetScissor(command, 0, 1, &scissor);
    vkCmdSetDepthBias(command, shadows.constant_bias, 0.0f, shadows.slope_bias);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(command, 0, 1, &vertex_buffer.handle, &offset);
    vkCmdBindIndexBuffer(command, index_buffer.handle, 0, VK_INDEX_TYPE_UINT16);
    for (uint32_t i = 0; i < object_count; ++i) {
        const VkDescriptorSet sets[] = {
            scene_descriptor_set, material_descriptor_sets[object_states[i].texture_index],
        };
        const uint32_t dynamic_offset = static_cast<uint32_t>(i * model_stride);
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
            0, 2, sets, 1, &dynamic_offset);
        vkCmdDrawIndexed(command, mesh_ranges[i].index_count, 1, mesh_ranges[i].first_index, 0, 0);
    }
    vkCmdEndRendering(command);
    const VkImageMemoryBarrier to_sample = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = shadow_texture.image,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(command, depth_stages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &to_sample);
    shadow_initialized = true;
}

} // namespace

// =========================================
// 8. Запуск и очистка: любой неудачный этап освобождает всё, что успел создать.
// Общий context ещё существует: main удалит его только после нашей shutdown().
void configureDemo(const DemoOptions& options) {
    shadows.enabled = options.shadows_enabled;
    shadows.show_visibility = options.show_visibility;
    if (options.vertical_light) { scene.light_direction = glm::vec3(0, -1, 0); }
    if (options.zero_light) { scene.light_direction = glm::vec3(0); }
    if (options.small_coverage) { shadows.coverage = 2.0f; }
    if (options.no_bias) { shadows.constant_bias = shadows.slope_bias = 0.0f; }
}

bool initialize() {
    if (!createShadowResources()
        || !prepareTextures()
        || !createGeometryBuffers()
        || !uploadStaticResources()
        || !createDescriptors()
        || !createGraphicsPipeline()
        || !createShadowPipeline()) {
        std::cerr << "Failed to initialize Lab 4 resources\n";
        shutdown();
        return false;
    }
    return true;
}
void shutdown() {
    auto& context = graphics::internal::context;
    // Иначе GPU мог бы продолжать читать память, которую мы уже вернули allocator.
    vkQueueWaitIdle(context.graphics_queue);
    destroyUploadResources();
    if (shadow_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
        shadow_pipeline = VK_NULL_HANDLE;
    }
    if (graphics_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(context.device, graphics_pipeline, nullptr);
        graphics_pipeline = VK_NULL_HANDLE;
    }
    if (pipeline_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
        pipeline_layout = VK_NULL_HANDLE;
    }
    if (descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
        descriptor_pool = VK_NULL_HANDLE; // Вместе с pool освобождены все его наборы.
    }
    scene_descriptor_set = VK_NULL_HANDLE;
    material_descriptor_sets = {};
    destroyTexture(shadow_texture);
    shadow_format = VK_FORMAT_UNDEFINED;
    shadow_initialized = false;
    destroyBuffer(model_buffer);
    model_stride = 0;
    destroyBuffer(scene_buffer);
    destroyBuffer(point_buffer);
    point_buffer_capacity = 0;
    spot_buffer_capacity = 0;
    max_storage_buffer_range = 0;
    destroyBuffer(spot_buffer);
    destroyBuffer(vertex_buffer);
    destroyBuffer(index_buffer);
    for (auto& staging : texture_staging_buffers) {
        destroyBuffer(staging);
    }
    destroyBuffer(geometry_staging_buffer);
    if (scene_set_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(context.device, scene_set_layout, nullptr);
        scene_set_layout = VK_NULL_HANDLE;
    }
    if (model_set_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(context.device, model_set_layout, nullptr);
        model_set_layout = VK_NULL_HANDLE;
    }
    for (auto& texture : loaded_textures) {
        destroyTexture(texture);
    }
    // Память выделила stb_image: возвращаем её этой же библиотеке, а не delete[].
    // Освобождение nullptr безопасно, в том числе если загрузка не удалась.
    for (auto& image : loaded_images) {
        stbi_image_free(image.pixels);
        image = {};
    }
}

// =========================================
// 9. Интерфейс меняет CPU-значения. Пока здесь нет анимации:
// неподвижная фигура позволяет отдельно увидеть влияние камеры и света.
// ImGui получает АДРЕСА полей; без них редактор не мог бы изменить наши значения.
void drawPointLightsUi() {
    if (!ImGui::CollapsingHeader("Point lights", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }
    const size_t limit = static_cast<size_t>(max_storage_buffer_range / sizeof(PointLightGpu));
    ImGui::Text("Point lights: %zu", point_lights.size());
    ImGui::BeginDisabled(point_lights.size() >= limit);
    if (ImGui::Button("Add point light")) {
        point_lights.push_back(PointLightState{});
        selected_point_light = point_lights.size() - 1;
    }
    ImGui::EndDisabled();
    if (point_lights.empty()) {
        selected_point_light = 0;
        ImGui::TextUnformatted("No point lights. Add one to edit it.");
        return;
    }
    selected_point_light = std::min(selected_point_light, point_lights.size() - 1);
    ImGui::SameLine();
    if (ImGui::Button("Remove point light")) {
        point_lights.erase(point_lights.begin() + static_cast<std::ptrdiff_t>(selected_point_light));
        // erase перемещает элементы vector. Ниже нельзя использовать старую ссылку
        // на удалённую лампу, поэтому заканчиваем этот раздел до следующего кадра.
        selected_point_light = point_lights.empty() ? 0
            : std::min(selected_point_light, point_lights.size() - 1);
        return;
    }
    const std::string preview = "Point " + std::to_string(selected_point_light + 1);
    if (ImGui::BeginCombo("Selected point", preview.c_str())) {
        for (size_t i = 0; i < point_lights.size(); ++i) {
            const std::string label = "Point " + std::to_string(i + 1);
            if (ImGui::Selectable(label.c_str(), i == selected_point_light)) {
                selected_point_light = i;
            }
        }
        ImGui::EndCombo();
    }
    // Ссылку берём ПОСЛЕ операций vector: Add/Remove могут изменить адреса элементов.
    auto& light = point_lights[selected_point_light];
    ImGui::DragFloat3("Point position", glm::value_ptr(light.position),
        0.03f, -20.0f, 20.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::ColorEdit3("Point color", glm::value_ptr(light.color));
    ImGui::SliderFloat("Point intensity", &light.intensity, 0.0f, 20.0f, "%.2f",
        ImGuiSliderFlags_AlwaysClamp);
}
void drawSpotLightsUi() {
    if (!ImGui::CollapsingHeader("Spotlights", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }
    const size_t limit = static_cast<size_t>(max_storage_buffer_range / sizeof(SpotLightGpu));
    ImGui::Text("Spotlights: %zu", spot_lights.size());
    ImGui::BeginDisabled(spot_lights.size() >= limit);
    if (ImGui::Button("Add spotlight")) {
        spot_lights.push_back(SpotLightState{});
        selected_spot_light = spot_lights.size() - 1;
    }
    ImGui::EndDisabled();
    if (spot_lights.empty()) {
        selected_spot_light = 0;
        ImGui::TextUnformatted("No spotlights. Add one to edit it.");
        return;
    }
    selected_spot_light = std::min(selected_spot_light, spot_lights.size() - 1);
    ImGui::SameLine();
    if (ImGui::Button("Remove spotlight")) {
        spot_lights.erase(spot_lights.begin() + static_cast<std::ptrdiff_t>(selected_spot_light));
        selected_spot_light = spot_lights.empty() ? 0
            : std::min(selected_spot_light, spot_lights.size() - 1);
        return; // После erase старые ссылки на элементы могли стать недействительными.
    }
    const std::string preview = "Spot " + std::to_string(selected_spot_light + 1);
    if (ImGui::BeginCombo("Selected spotlight", preview.c_str())) {
        for (size_t i = 0; i < spot_lights.size(); ++i) {
            const std::string label = "Spot " + std::to_string(i + 1);
            if (ImGui::Selectable(label.c_str(), i == selected_spot_light)) {
                selected_spot_light = i;
            }
        }
        ImGui::EndCombo();
    }
    auto& light = spot_lights[selected_spot_light];
    ImGui::DragFloat3("Spot position", glm::value_ptr(light.position),
        0.03f, -20.0f, 20.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    // Это направление лучей, НЕ координаты точки, на которую смотрит фонарик.
    ImGui::DragFloat3("Spot ray direction", glm::value_ptr(light.direction),
        0.02f, -10.0f, 10.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    if (glm::dot(light.direction, light.direction) < 0.000001f) {
        ImGui::TextUnformatted("Zero direction: using (0, 0, -1).");
    }
    ImGui::ColorEdit3("Spot color", glm::value_ptr(light.color));
    ImGui::SliderFloat("Spot intensity", &light.intensity, 0.0f, 20.0f, "%.2f",
        ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Inner half-angle", &light.inner_angle_degrees,
        0.0f, 89.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
    light.outer_angle_degrees = std::max(light.outer_angle_degrees, light.inner_angle_degrees);
    ImGui::SliderFloat("Outer half-angle", &light.outer_angle_degrees,
        light.inner_angle_degrees, 89.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
    ImGui::TextUnformatted("Angles: from the axis to the cone edge.");
}
// =========================================
// Управление меняет обычные CPU-поля camera.position/yaw/pitch. Дальше уже
// существующий render() построит новую view-projection и передаст её GPU.
// Никаких новых шейдеров, буферов или дескрипторов для перемещения не нужно.
void processInput(GLFWwindow* window, double delta_seconds) {
    auto& controls = camera_controls;
    const bool right_down = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    const bool right_pressed = right_down && !controls.right_button_was_down;
    controls.right_button_was_down = right_down;

    // При Alt+Tab и сворачивании нельзя двигать камеру по старым состояниям
    // кнопок. Возвращаем обычный курсор, даже если ПКМ не успели отпустить.
    // Нулевой шаг main передаёт также при недоступной области рисования.
    if (delta_seconds <= 0.0 || !glfwGetWindowAttrib(window, GLFW_FOCUSED)
            || glfwGetWindowAttrib(window, GLFW_ICONIFIED)) {
        if (controls.looking) {
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
            controls.looking = false;
        }
        return;
    }

    const auto& io = ImGui::GetIO();
    const bool editing = io.WantCaptureKeyboard || io.WantTextInput || ImGui::IsAnyItemActive();
    const bool escape = glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS;
    if (controls.looking && (!right_down || escape || editing)) {
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        controls.looking = false;
    }
    // Начинать осмотр можно только НОВЫМ нажатием вне интерфейса. Удержание
    // ПКМ на панели с последующим уходом мыши с неё не захватит курсор внезапно.
    if (right_pressed && !escape && !editing && !io.WantCaptureMouse) {
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
        controls.looking = true;
        // GLFW даёт неограниченное виртуальное положение: край монитора не
        // мешает поворачивать камеру. После захвата запоминаем новую точку
        // отсчёта, чтобы первый поворот не был скачком от старой позиции.
        glfwGetCursorPos(window, &controls.cursor_x, &controls.cursor_y);
    }
    if (controls.looking) {
        double x = 0.0, y = 0.0;
        glfwGetCursorPos(window, &x, &y);
        constexpr float sensitivity = 0.12f; // Градусы поворота на единицу сдвига мыши.
        auto& camera = scene.camera;
        // Вправо — увеличиваем yaw. В оконных координатах Y растёт вниз,
        // поэтому вычитаем сдвиг Y: движение мыши вверх поднимает взгляд.
        camera.yaw_degrees = std::remainder(camera.yaw_degrees
            + static_cast<float>(x - controls.cursor_x) * sensitivity, 360.0f);
        camera.pitch_degrees = std::clamp(camera.pitch_degrees
            - static_cast<float>(y - controls.cursor_y) * sensitivity, -89.0f, 89.0f);
        controls.cursor_x = x;
        controls.cursor_y = y;
    }
    if (editing || escape) {
        return; // Ввод числа или перетаскивание настройки не управляет камерой.
    }

    auto& camera = scene.camera;
    const glm::vec3 forward = cameraForward(camera);
    // cross даёт направление поперёк взгляда и мировой вертикали. Для взгляда
    // вдоль -Z результат направлен вдоль +X: это правая сторона камеры.
    const glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0, 1, 0)));
    glm::vec3 movement(0.0f);
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) movement += forward;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) movement -= forward;
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) movement += right;
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) movement -= right;
    if (glm::dot(movement, movement) > 0.000001f) {
        constexpr float speed = 3.0f; // Единицы мира в секунду, НЕ на один кадр.
        // Нормализация не даёт W+D двигать быстрее одной W. Умножение на время
        // делает скорость одинаковой при разной частоте кадров. Ограничение
        // длинного шага защищает от скачка после паузы/задержки приложения.
        const float dt = static_cast<float>(std::clamp(delta_seconds, 0.0, 0.05));
        camera.position += glm::normalize(movement) * speed * dt;
    }
}

void update(double time) {
    animation_time = static_cast<float>(time);
    ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_Once);
    ImGui::SetNextWindowSize(ImVec2(346, 830), ImGuiCond_Once);
    ImGui::Begin("Lab 4 - Shadow mapping");
    ImGui::TextUnformatted("2 octahedra + textured floor");
    if (ImGui::CollapsingHeader("Shadow mapping", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("Depth map: %u x %u", shadow_map_size, shadow_map_size);
        ImGui::Checkbox("Enable sun shadows", &shadows.enabled);
        ImGui::Checkbox("Show sun visibility", &shadows.show_visibility);
        ImGui::SliderFloat("Ortho coverage", &shadows.coverage, 2.0f, 24.0f, "%.1f units",
            ImGuiSliderFlags_AlwaysClamp);
        ImGui::Text("Covered area: %.1f x %.1f", shadows.coverage, shadows.coverage);
        ImGui::SliderFloat("Depth bias constant", &shadows.constant_bias, 0.0f, 8.0f, "%.2f",
            ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Depth bias slope", &shadows.slope_bias, 0.0f, 6.0f, "%.2f",
            ImGuiSliderFlags_AlwaysClamp);
        if (ImGui::Button("Reset shadows")) { shadows = ShadowState{}; }
        ImGui::TextWrapped("White = sun visible; black = shadow. Only sunlight is shadowed.");
    }
    ImGui::Checkbox("Show normals (debug)", &scene.show_normals);
    ImGui::Checkbox("Show UV coordinates (debug)", &scene.show_uv);
    ImGui::Checkbox("Disable all lighting", &scene.disable_lighting);
    ImGui::Text("Materials: %u", texture_count);
    ImGui::Text("Active point lights: %zu", point_lights.size());
    ImGui::Text("Active spotlights: %zu", spot_lights.size());

    if (ImGui::CollapsingHeader("Camera")) {
        ImGui::TextUnformatted("WASD: fly | Hold RMB outside panel: look");
        ImGui::TextUnformatted("Release RMB or press Esc: free cursor");
        auto& camera = scene.camera;
        ImGui::DragFloat3("Camera position", glm::value_ptr(camera.position),
            0.03f, -20.0f, 20.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Yaw", &camera.yaw_degrees, -180.0f, 180.0f, "%.1f deg",
            ImGuiSliderFlags_AlwaysClamp);
        // При +/-90 направление совпало бы с вертикальной осью lookAt:
        // не осталось бы однозначного направления "вправо". Ограничиваем наклон.
        ImGui::SliderFloat("Pitch", &camera.pitch_degrees, -89.0f, 89.0f, "%.1f deg",
            ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Field of view", &camera.field_of_view, 15.0f, 100.0f, "%.1f deg",
            ImGuiSliderFlags_AlwaysClamp);
        if (ImGui::Button("Reset camera")) {
            camera = CameraState{};
        }
    }
    if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::DragFloat3("Ray direction", glm::value_ptr(scene.light_direction),
            0.02f, -1.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::ColorEdit3("Light color", glm::value_ptr(scene.light_color));
        ImGui::SliderFloat("Light intensity", &scene.light_intensity, 0.0f, 3.0f, "%.2f",
            ImGuiSliderFlags_AlwaysClamp);
        ImGui::ColorEdit3("Ambient color", glm::value_ptr(scene.ambient_color));
        ImGui::SliderFloat("Ambient intensity", &scene.ambient_intensity, 0.0f, 1.0f, "%.2f",
            ImGuiSliderFlags_AlwaysClamp);
    }
    drawPointLightsUi();
    drawSpotLightsUi();
    if (ImGui::CollapsingHeader("Model / material", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::RadioButton("Object 1", &selected_object, 0);
        ImGui::SameLine();
        ImGui::RadioButton("Object 2", &selected_object, 1);
        ImGui::SameLine();
        ImGui::RadioButton("Floor", &selected_object, 2);
        // Ссылка: редактируем оригинал выбранного состояния, не временную копию.
        auto& object = object_states[selected_object];
        ImGui::Combo("Material", &object.texture_index, texture_names.data(),
            static_cast<int>(texture_names.size()));
        ImGui::TextUnformatted(specular_image_indices[object.texture_index] == black_image_index
            ? "Specular map: black 1x1 (no highlight)" : "Specular map: loaded");
        ImGui::TextUnformatted(emissive_image_indices[object.texture_index] == black_image_index
            ? "Emissive map: black 1x1 (no glow)" : "Emissive map: loaded");
        ImGui::SliderFloat("Emissive intensity", &object.emissive_intensity, 0.0f, 3.0f, "%.2f");
        ImGui::Checkbox("Animated sampling", &object.animated_sampling);
        if (object.animated_sampling) {
            ImGui::SliderFloat("Effect speed", &object.effect_speed, 0.0f, 3.0f, "%.2f");
        }
        ImGui::ColorEdit3("Albedo tint", glm::value_ptr(object.albedo));
        ImGui::ColorEdit3("Specular color", glm::value_ptr(object.specular_color));
        ImGui::SliderFloat("Shininess", &object.shininess, 1.0f, 256.0f, "%.0f",
            ImGuiSliderFlags_AlwaysClamp);
        ImGui::DragFloat3("Model position", glm::value_ptr(object.position),
            0.02f, -5.0f, 5.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::DragFloat3("Model rotation", glm::value_ptr(object.rotation_degrees),
            1.0f, -180.0f, 180.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        // Нулевой масштаб сделал бы model необратимой: normal_matrix нельзя получить.
        ImGui::DragFloat3("Model scale", glm::value_ptr(object.scale),
            0.01f, 0.1f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    }
    ImGui::End();
}

// =========================================
// 10. Подготовка картинки. prepare() уже дождался предыдущей работы GPU:
// можно перезаписать буферы, а затем записать команды чтения этих новых данных.
// Сами команды будут отправлены GPU шаблоном ПОСЛЕ возврата из этой функции.
bool render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;
	if (fd.command_buffer == VK_NULL_HANDLE || fd.framebuffer == VK_NULL_HANDLE) {
		std::cerr << "No valid framebuffer or command buffer for rendering\n";
		return false;
	}
    if (!uploadFrameData()) {
        return false;
    }
	if (vkResetCommandBuffer(fd.command_buffer, 0) != VK_SUCCESS) {
		std::cerr << "Failed to reset application command buffer\n";
		return false;
	}
	const VkCommandBufferBeginInfo command_buffer_begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        // Эту запись отправим один раз; в следующем кадре сбросим и запишем новые команды.
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	if (vkBeginCommandBuffer(fd.command_buffer, &command_buffer_begin) != VK_SUCCESS) {
		std::cerr << "Failed to begin application command buffer\n";
		return false;
	}
    // Первый проход каждого кадра: солнце -> глубина. Второй: камера -> цвет.
    renderShadowMap(fd.command_buffer);
	const std::array<VkClearValue, 2> clear_values = {{
		{ .color = { .float32 = { 0.04f, 0.05f, 0.08f, 1.0f } } },
		{ .depthStencil = { .depth = 1.0f, .stencil = 0 } },
	}};
	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .offset = { 0, 0 }, .extent = context.swapchain_extent },
		.clearValueCount = static_cast<uint32_t>(clear_values.size()),
		.pClearValues = clear_values.data(),
	};
	vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
					  graphics_pipeline);
	const VkViewport viewport = {
		.x = static_cast<float>(sceneViewportLeft()),
		.y = 0.0f,
		.width = static_cast<float>(context.swapchain_extent.width - sceneViewportLeft()),
		.height = static_cast<float>(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	const VkRect2D scissor = {
		.offset = { static_cast<int32_t>(sceneViewportLeft()), 0 },
		.extent = {context.swapchain_extent.width - sceneViewportLeft(), context.swapchain_extent.height},
	};
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
	const VkDeviceSize vertex_offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer.handle, &vertex_offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer.handle, 0, VK_INDEX_TYPE_UINT16);
	// Набор выбирает картинку, динамический сдвиг — свойства текущей фигуры.
    for (uint32_t i = 0; i < object_count; ++i) {
        const auto& state = object_states[i];
        const VkDescriptorSet sets[] = {
            scene_descriptor_set, material_descriptor_sets[state.texture_index],
        };
        const uint32_t dynamic_offset = static_cast<uint32_t>(i * model_stride);
		vkCmdBindDescriptorSets(
			fd.command_buffer,
			VK_PIPELINE_BIND_POINT_GRAPHICS,
			pipeline_layout,
			0,
			2, sets,
			1, &dynamic_offset
		);
        // Параметры эффекта записываем в команды отдельно перед каждой фигурой.
        const SamplingPush sampling = {
            animation_time, state.effect_speed, state.animated_sampling ? 1u : 0u,
        };
        vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
            0, sizeof(sampling), &sampling);
		vkCmdDrawIndexed(fd.command_buffer, mesh_ranges[i].index_count, 1, mesh_ranges[i].first_index, 0, 0);
	}
	vkCmdEndRenderPass(fd.command_buffer);
	if (vkEndCommandBuffer(fd.command_buffer) != VK_SUCCESS) {
		std::cerr << "Failed to end application command buffer\n";
		return false;
	}
	return true;
}
} // namespace application
