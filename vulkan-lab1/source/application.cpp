#include "application.hpp"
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
#include <imgui.h>
namespace application {
namespace {

struct Vertex {
	float x;
	float y;
	float z;
};
using Matrix4 = glm::mat4;

struct AnimationState {
	bool playing = true;
	double phase = 0.0;
	float speed = 1.0f;
	float radius = 0.35f;
	float depth = 0.20f;
};
struct ObjectState {
	glm::vec3 position{0.0f};
	glm::vec3 rotation_degrees{0.0f};
	glm::vec3 scale{0.55f};
	glm::vec4 base_color{1.0f};
	AnimationState animation;
};
constexpr uint32_t object_count = 2;
const std::array<ObjectState, object_count> initial_object_states{{
	{.position = glm::vec3(-0.8f, 0.0f, 0.0f)},
	{.position = glm::vec3( 0.8f, 0.0f, 0.0f)},
}};
std::array<ObjectState, object_count> object_states = initial_object_states;
// 0 - 1 oct, 1 - 2 oct
int selected_object = 0;

// Раскладка std140.
struct TransformUniforms {
	alignas(16) Matrix4 model;
	alignas(16) Matrix4 view;
	alignas(16) Matrix4 projection;
	alignas(16) glm::vec4 color;
};
bool use_perspective_projection = false;
double previous_update_time = 0.0;
bool has_previous_update_time = false;

void advanceAnimation(double time) {
	if (!has_previous_update_time) {
		previous_update_time = time;
		has_previous_update_time = true;
		return;
	}
	const double elapsed_seconds = time - previous_update_time;
	previous_update_time = time; // Обновляем даже на паузе: Play не включает время ожидания.
	if (elapsed_seconds <= 0.0) {
		return;
	}
	constexpr double full_turn = 6.28318530717958647692;
	for (auto& object : object_states) {
		auto& animation = object.animation;
		if (!animation.playing) {
			continue;
		}
		animation.phase = std::fmod(
			animation.phase + elapsed_seconds * static_cast<double>(animation.speed),
			full_turn);
	}
}

Matrix4 createProjectionMatrix() {
	Matrix4 matrix{1.0f};
	const auto extent = graphics::internal::context.swapchain_extent;
	const float aspect_ratio = extent.width > 0 && extent.height > 0
		? static_cast<float>(extent.width) / static_cast<float>(extent.height)
		: 1.0f;
	constexpr float near_plane = 0.1f;
	constexpr float far_plane = 10.0f;
	if (use_perspective_projection) {
		matrix = glm::perspectiveRH_ZO(
			glm::radians(60.0f),
			aspect_ratio,
			near_plane,
			far_plane
		);
	} else {
		constexpr float half_size = 1.5f;
		const float half_width = half_size * aspect_ratio;
		matrix = glm::orthoRH_ZO(
			-half_width, half_width,
			-half_size, half_size,
			near_plane, far_plane
		);
	}
	matrix[1][1] *= -1.0f;
	return matrix;
}


Matrix4 createModelMatrix(const ObjectState& state) {
	const auto& animation = state.animation;
	const float phase = static_cast<float>(animation.phase);
	const glm::vec3 animated_offset{
		animation.radius * glm::sin(phase),
		0.5f * animation.radius * glm::sin(2.0f * phase),
		animation.depth * glm::sin(3.0f * phase)
	};
	const glm::vec3 animated_rotation_degrees{
		20.0f * glm::sin(phase),
		glm::degrees(phase),
		15.0f * glm::sin(2.0f * phase)
	};
	const glm::vec3 position = state.position + animated_offset;
	const glm::vec3 rotation_degrees = state.rotation_degrees + animated_rotation_degrees;
	Matrix4 model{1.0f};
	model = glm::translate(model, position);
	model = glm::rotate(model, glm::radians(rotation_degrees.z),
		glm::vec3(0.0f, 0.0f, 1.0f));
	model = glm::rotate(model, glm::radians(rotation_degrees.y),
		glm::vec3(0.0f, 1.0f, 0.0f));
	model = glm::rotate(model, glm::radians(rotation_degrees.x),
		glm::vec3(1.0f, 0.0f, 0.0f));
	model = glm::scale(model, state.scale);
	return model;
}

// Октаэдр: шесть вершин и восемь треугольников. Геометрия общая для двух фигур.
constexpr std::array<Vertex, 6> vertices = {{
	{ 0.0f,  1.0f,  0.0f},
	{ 0.0f, -1.0f,  0.0f},
	{ 1.0f,  0.0f,  0.0f},
	{ 0.0f,  0.0f,  1.0f},
	{-1.0f,  0.0f,  0.0f},
	{ 0.0f,  0.0f, -1.0f},
}};

constexpr std::array<uint16_t, 24> indices = {{
	0, 2, 3,
	0, 3, 4,
	0, 4, 5,
	0, 5, 2,
	1, 3, 2,
	1, 4, 3,
	1, 5, 4,
	1, 2, 5,
}};
VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_buffer_allocation = VK_NULL_HANDLE;
VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_buffer_allocation = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline graphics_pipeline = VK_NULL_HANDLE;
VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
struct ObjectResources {
	VkBuffer uniform_buffer = VK_NULL_HANDLE;
	VmaAllocation uniform_allocation = VK_NULL_HANDLE;
	VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
};
std::array<ObjectResources, object_count> objects{};
// ==================== Буферы геометрии и настроек ====================
// VMA выделяет память, доступную CPU. Копирование также делает нужный flush.
bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data,
	VkBuffer& buffer, VmaAllocation& allocation) {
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
		&buffer, &allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create buffer\n";
		return false;
	}
	if (data && vmaCopyMemoryToAllocation(context.allocator, data, allocation,
		0, size) != VK_SUCCESS) {
		std::cerr << "Failed to copy buffer data\n";
		return false;
	}
	return true;
}

bool createUniformDescriptors() {
	auto& context = graphics::internal::context;
	const VkDescriptorSetLayoutBinding uniform_binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
	};
	const VkDescriptorSetLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &uniform_binding,
	};
	if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr,
		&descriptor_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create uniform descriptor set layout\n";
		return false;
	}
	const VkDescriptorPoolSize pool_size = {
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = object_count,
	};
	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = object_count,
		.poolSizeCount = 1,
		.pPoolSizes = &pool_size,
	};
	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr,
		&descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create uniform descriptor pool\n";
		return false;
	}
	for (auto& object : objects) {
		if (!createBuffer(sizeof(TransformUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
			nullptr, object.uniform_buffer, object.uniform_allocation)) {
			std::cerr << "Failed to create object uniform buffer\n";
			return false;
		}
		const VkDescriptorSetAllocateInfo allocate_info = {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = descriptor_pool,
			.descriptorSetCount = 1,
			.pSetLayouts = &descriptor_set_layout,
		};
		if (vkAllocateDescriptorSets(context.device, &allocate_info,
			&object.descriptor_set) != VK_SUCCESS) {
			std::cerr << "Failed to allocate object descriptor set\n";
			return false;
		}
		const VkDescriptorBufferInfo descriptor_buffer = {
			.buffer = object.uniform_buffer,
			.offset = 0,
			.range = sizeof(TransformUniforms),
		};
		const VkWriteDescriptorSet write = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = object.descriptor_set,
			.dstBinding = 0,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &descriptor_buffer,
		};
		vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
	}
	return true;
}

bool updateUniformBuffer(const TransformUniforms& transform, ObjectResources& object) {
	if (vmaCopyMemoryToAllocation(graphics::internal::context.allocator, &transform,
		object.uniform_allocation, 0, sizeof(transform)) != VK_SUCCESS) {
		std::cerr << "Failed to update object uniform buffer\n";
		return false;
	}
	return true;
}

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
	const VkVertexInputAttributeDescription position_attribute = {
		.location = 0,
		.binding = 0,
		.format = VK_FORMAT_R32G32B32_SFLOAT,
		.offset = offsetof(Vertex, x),
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 1,
		.pVertexAttributeDescriptions = &position_attribute,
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
	// В месте set 0 подключаем один набор. Перед вторым Draw заменяем его другим.
	const VkPipelineLayoutCreateInfo pipeline_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &descriptor_set_layout,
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
bool createVertexBuffer() {
	return createBuffer(sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
		vertices.data(), vertex_buffer, vertex_buffer_allocation);
}
bool createIndexBuffer() {
	return createBuffer(sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
		indices.data(), index_buffer, index_buffer_allocation);
}
}

bool initialize() {
	if (!createVertexBuffer()) {
		shutdown();
		return false;
	}
	if (!createIndexBuffer()) {
		shutdown();
		return false;
	}
	if (!createUniformDescriptors()) {
		shutdown();
		return false;
	}
	if (!createGraphicsPipeline()) {
		shutdown();
		return false;
	}
	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);
	if (descriptor_pool != VK_NULL_HANDLE) {
		vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
		descriptor_pool = VK_NULL_HANDLE;
	}
	for (auto& object : objects) {
		object.descriptor_set = VK_NULL_HANDLE;
		if (object.uniform_buffer != VK_NULL_HANDLE) {
			vmaDestroyBuffer(context.allocator, object.uniform_buffer, object.uniform_allocation);
			object.uniform_buffer = VK_NULL_HANDLE;
			object.uniform_allocation = VK_NULL_HANDLE;
		}
	}
	if (vertex_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_buffer_allocation);
		vertex_buffer = VK_NULL_HANDLE;
		vertex_buffer_allocation = VK_NULL_HANDLE;
	}
	if (index_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, index_buffer, index_buffer_allocation);
		index_buffer = VK_NULL_HANDLE;
		index_buffer_allocation = VK_NULL_HANDLE;
	}
	if (graphics_pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, graphics_pipeline, nullptr);
		graphics_pipeline = VK_NULL_HANDLE;
	}
	if (pipeline_layout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
		pipeline_layout = VK_NULL_HANDLE;
	}
	if (descriptor_set_layout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);
		descriptor_set_layout = VK_NULL_HANDLE;
	}
}

void update(double time) {
	advanceAnimation(time);
	ImGui::SetNextWindowSize(ImVec2(380.0f, 550.0f), ImGuiCond_Once);
	ImGui::Begin("Lab 1 - Controls");
	ImGui::Text("Octahedron vertices: %zu", vertices.size());
	ImGui::Text("Octahedron triangles: %zu", indices.size() / 3);
	ImGui::Text("Objects: %u | one descriptor set per object", object_count);
	ImGui::RadioButton("Object 1", &selected_object, 0);
	ImGui::SameLine();
	ImGui::RadioButton("Object 2", &selected_object, 1);
	auto& current_object = object_states[selected_object]; // Ссылка, не копия.
	auto& animation = current_object.animation;
	ImGui::ColorEdit3("Object color", glm::value_ptr(current_object.base_color),
		ImGuiColorEditFlags_Float);
	ImGui::Separator();
	ImGui::Text("Animation controls: Object %d", selected_object + 1);
	if (ImGui::Button(animation.playing ? "Pause" : "Play")) {
		animation.playing = !animation.playing;
	}
	ImGui::SameLine();
	if (ImGui::Button("Reset animation")) {
		animation.phase = 0.0;
		animation.playing = false;
	}
	ImGui::SliderFloat("Speed (rad/s)", &animation.speed,
		0.0f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::SliderFloat("Trajectory radius", &animation.radius,
		0.0f, 0.8f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::SliderFloat("Depth amplitude", &animation.depth,
		0.0f, 0.5f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::Text("%s | phase: %.2f rad", animation.playing ? "Playing" : "Paused",
		animation.phase);
	if (ImGui::RadioButton("Orthographic", !use_perspective_projection)) {
		use_perspective_projection = false;
	}
	if (ImGui::RadioButton("Perspective", use_perspective_projection)) {
		use_perspective_projection = true;
	}
	ImGui::Separator();
	ImGui::TextUnformatted("Object transform: X / Y / Z");
	ImGui::DragFloat3("Position", glm::value_ptr(current_object.position),
		0.02f, -2.0f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::DragFloat3("Rotation (degrees)", glm::value_ptr(current_object.rotation_degrees),
		1.0f, -180.0f, 180.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::DragFloat3("Scale", glm::value_ptr(current_object.scale),
		0.01f, 0.1f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	if (ImGui::Button("Reset manual transform")) {
		const auto& initial = initial_object_states[selected_object];
		current_object.position = initial.position;
		current_object.rotation_degrees = initial.rotation_degrees;
		current_object.scale = initial.scale;
	}
	ImGui::End();
}

// ==================== Запись кадра ====================
// prepare дождался прошлого кадра. Обновляем буферы, затем записываем команды.
// Отправку на GPU и показ окна выполняет шаблон после возврата из render.
bool render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;
	if (fd.command_buffer == VK_NULL_HANDLE || fd.framebuffer == VK_NULL_HANDLE) {
		std::cerr << "No valid framebuffer or command buffer for rendering\n";
		return false;
	}
	const Matrix4 view = glm::translate(Matrix4{1.0f}, glm::vec3(0.0f, 0.0f, -3.0f));
	const Matrix4 projection = createProjectionMatrix();
	for (uint32_t i = 0; i < object_count; ++i) {
		const TransformUniforms transform = {
			.model = createModelMatrix(object_states[i]),
			.view = view,
			.projection = projection,
			.color = object_states[i].base_color,
		};
		if (!updateUniformBuffer(transform, objects[i])) {
			return false;
		}
	}
	if (vkResetCommandBuffer(fd.command_buffer, 0) != VK_SUCCESS) {
		std::cerr << "Failed to reset application command buffer\n";
		return false;
	}
	const VkCommandBufferBeginInfo command_buffer_begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        // Я запишу эти команды, ты выполнишь их ровно один раз, а в следующем кадре я запишу новые
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	if (vkBeginCommandBuffer(fd.command_buffer, &command_buffer_begin) != VK_SUCCESS) {
		std::cerr << "Failed to begin application command buffer\n";
		return false;
	}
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
		.x = 0.0f,
		.y = 0.0f,
		.width = static_cast<float>(context.swapchain_extent.width),
		.height = static_cast<float>(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	const VkRect2D scissor = {
		.offset = { 0, 0 },
		.extent = context.swapchain_extent,
	};
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
	const VkDeviceSize vertex_offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, &vertex_offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT16);
	// Не очищаем цвет/глубину между фигурами: они должны быть на одной картинке.
	// У каждой отдельный буфер: Bind не сохраняет копию его содержимого.
	for (const auto& object : objects) {
		vkCmdBindDescriptorSets(
			fd.command_buffer,
			VK_PIPELINE_BIND_POINT_GRAPHICS,
			pipeline_layout,
			0,
			1, &object.descriptor_set,
			0, nullptr
		);
		vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(indices.size()), 1, 0, 0, 0);
	}
	vkCmdEndRenderPass(fd.command_buffer);
	if (vkEndCommandBuffer(fd.command_buffer) != VK_SUCCESS) {
		std::cerr << "Failed to end application command buffer\n";
		return false;
	}
	return true;
}
}
