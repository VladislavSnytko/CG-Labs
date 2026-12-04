#version 450

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec2 textureUV;
layout(location = 3) in vec4 shadowPosition;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0, std140) uniform SceneParameters {
    mat4 viewProjection;
    mat4 shadowProjection;
    vec4 cameraPosition;
    vec4 ambientColorIntensity;
    vec4 lightDirection; // направление движения лучей направленного источника
    vec4 lightColorIntensity;
    /*x — количество точечных источников
    y — количество прожекторов
    z — показывать нормали: 0 — нет, 1 — да
    w — показывать UV: 0 — нет, 1 — да*/
    uvec4 countsAndOptions;
    uvec4 shadowOptions;
} scene;
layout(set = 0, binding = 3) uniform sampler2DShadow shadowMap;

float sunVisibility() {
    if (scene.shadowOptions.x == 0u || shadowPosition.w <= 0.0) {
        return 1.0;
    }
    vec3 projected = shadowPosition.xyz / shadowPosition.w;
    // У Vulkan Z уже в [0,1]; только X/Y переводим из [-1,1] в UV.
    vec2 uv = projected.xy * 0.5 + 0.5;
    if (projected.z <= 0.0 || projected.z >= 1.0
        || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) {
        return 1.0; // За пределами карты считаем солнце видимым.
    }
    // Сравниваем reference < записанной глубины. Результат — видимость солнца.
    return texture(shadowMap, vec3(uv, projected.z));
}

layout(set = 1, binding = 0, std140) uniform ModelParameters {
    mat4 model;
    mat4 normalMatrix; // transpose(inverse(model))
    vec4 albedo;
    vec4 specularColor; // цвет и сила блика
    float shininess; // Степень, управляющая резкостью блика; один float, как в C++.
    float emissiveIntensity;
} object;

// set 1, binding 1 совпадают с model_bindings и writeTextureDescriptor в C++.
layout(set = 1, binding = 1) uniform sampler2D albedoTexture;
layout(set = 1, binding = 2) uniform sampler2D specularTexture;
layout(set = 1, binding = 3) uniform sampler2D emissiveTexture;

// Совпадает с SamplingPush в C++; параметры относятся к текущей рисуемой фигуре.
layout(push_constant) uniform SamplingParameters {
    float time;
    float speed;
    uint enabled;
} sampling;

// storage buffer хранит последовательность ламп, реальное число включённых элементов приходит в countsAndOptions.x
struct PointLight {
    vec4 positionIntensity; // xyz — мировая позиция лампы, w — её сила.
    vec4 color;
};
layout(set = 0, binding = 1, std430) readonly buffer PointLightArray {
    PointLight values[];
} pointLights;

// Прожекторы передаются отдельно, число активных записей приходит в countsAndOptions.y
struct SpotLight {
    vec4 positionIntensity;
    vec4 color;
    vec4 directionInnerCos; // xyz — куда летят лучи, w — cos внутреннего угла
    vec4 outerCos;          // x — cos наружного угла
};
layout(set = 0, binding = 2, std430) readonly buffer SpotLightArray {
    SpotLight values[];
} spotLights;

// L направлен ОТ поверхности к источнику
vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, vec3 specular) {
    float facing = max(dot(N, L), 0.0); // коэффициент матовой освещённости
    if (facing <= 0.0) {
        return vec3(0.0); // Не рисуем блик на отвернувшейся от света стороне.
    }

    // H лежит между направлением к свету и направлением к наблюдателю
    // max в делителе защищает вырожденный случай L == -V от деления на 0
    vec3 sum = L + V;
    vec3 H = sum / max(length(sum), 0.0001);
    float shininess = object.shininess; // Параметр "гладкости" поверхности, чем больше, тем меньше блик
    float highlight = pow(max(dot(N, H), 0.0), shininess); // Чем больше угол между нормалью и H, тем меньше блик, коэффициент блика
    return radiance * (albedo * facing
        + specular * highlight);
}

void main() {
    float visibility = sunVisibility();
    if (scene.shadowOptions.y != 0u) {
        outColor = vec4(vec3(visibility), 1.0);
        return;
    }
    // Проверяем весь путь UV до фрагмента: U даёт красный, V — зелёный.
    // Этот диагностический режим имеет приоритет над показом нормалей.
    if (scene.countsAndOptions.w != 0u) {
        outColor = vec4(textureUV, 0.0, 1.0);
        return;
    }

    // После распределения данных внутри треугольника длина направления
    // может измениться, поэтому нормализуем его повторно именно здесь
    vec3 N = normalize(worldNormal);
    vec3 toCamera = scene.cameraPosition.xyz - worldPosition;
    vec3 V = toCamera / max(length(toCamera), 0.0001);

    // направления [-1,1] переводим в RGB [0,1].
    // На одной плоской грани цвет должен быть одинаковым во всех точках
    if (scene.countsAndOptions.z != 0u) {
        outColor = vec4(N * 0.5 + 0.5, 1.0);
        return;
    }

    vec3 textureColor;
    vec3 specularMask;
    vec3 emission;
    if (sampling.enabled != 0u) {
        float t = sampling.time * sampling.speed;
        // Одна картинка читается в двух местах: первая выборка смещается по U,
        // вторая повторяется вдвое чаще и смещается по V. REPEAT повторяет изображение.
        vec2 uv1 = textureUV + vec2(0.08 * t, 0.0);
        vec2 uv2 = textureUV * 2.0 + vec2(0.0, -0.05 * t);
        vec3 first = texture(albedoTexture, uv1).rgb;
        vec3 second = texture(albedoTexture, uv2).rgb;
        // Каждый цветовой канал плавно меняет силу от 0.5 до 1.0.
        vec3 modulation = 0.75 + 0.25 * sin(vec3(t) + vec3(0.0, 2.0, 4.0));
        textureColor = mix(first, second, 0.5) * modulation;
        // Карта блеска следует тем же UV, что и основной цвет.
        specularMask = mix(texture(specularTexture, uv1).rgb,
            texture(specularTexture, uv2).rgb, 0.5);
        emission = mix(texture(emissiveTexture, uv1).rgb,
            texture(emissiveTexture, uv2).rgb, 0.5);
    } else {
        textureColor = texture(albedoTexture, textureUV).rgb;
        specularMask = texture(specularTexture, textureUV).rgb;
        emission = texture(emissiveTexture, textureUV).rgb;
    }
    vec3 albedo = textureColor * object.albedo.rgb;
    // Чёрный тексель обнуляет блик, белый сохраняет силу из настроек материала.
    vec3 specular = specularMask * object.specularColor.rgb;

    // Ambient — упрощённый фоновый вклад, не настоящий расчёт отражений комнаты
    vec3 result = scene.ambientColorIntensity.rgb
        * scene.ambientColorIntensity.a * albedo;


    // от поверхности к источнику
    vec3 L = -scene.lightDirection.xyz;
    vec3 radiance = scene.lightColorIntensity.rgb * scene.lightColorIntensity.a;
    result += visibility * blinnPhong(N, V, L, radiance, albedo, specular);

    uint pointCount = min(scene.countsAndOptions.x, uint(pointLights.values.length()));
    for (uint i = 0u; i < pointCount; ++i) {
        PointLight light = pointLights.values[i];
        vec3 toLight = light.positionIntensity.xyz - worldPosition;
        float distanceSquared = dot(toLight, toLight);
        if (distanceSquared < 0.00000001) {
            continue; // В точном центре лампы направление не определено
        }
        vec3 pointDirection = toLight / sqrt(distanceSquared);
        // Вдвое дальше -> вчетверо слабее, малый нижний предел расстояния
        // защищает расчёт возле самой лампы, это не настройка дальности света
        vec3 pointRadiance = light.color.rgb * light.positionIntensity.w
            / max(distanceSquared, 0.0001);
        result += blinnPhong(N, V, pointDirection, pointRadiance, albedo, specular);
    }
    // У фонарика есть и расстояние до поверхности, и ограничение по направлению
    // сначала определяем, попал ли участок внутрь его светового конуса
    uint spotCount = min(scene.countsAndOptions.y, uint(spotLights.values.length()));
    for (uint i = 0u; i < spotCount; ++i) {
        SpotLight light = spotLights.values[i];
        vec3 toLight = light.positionIntensity.xyz - worldPosition;
        float distanceSquared = dot(toLight, toLight);
        if (distanceSquared < 0.00000001) {
            continue;
        }
        vec3 spotDirection = toLight / sqrt(distanceSquared);
        // spotDirection смотрит К лампе. Для проверки конуса нужна обратная
        // стрелка: ОТ лампы к поверхности, поэтому перед ней стоит минус
        float cosAngle = dot(-spotDirection, light.directionInnerCos.xyz);
        float innerCos = light.directionInnerCos.w;
        float outerCos = light.outerCos.x;
        float cone;
        if (innerCos <= outerCos) {
            // Одинаковые углы дают резкую границу. smoothstep с одинаковыми
            // порогами не определён: отдельно обрабатываем этот случай
            cone = cosAngle >= outerCos ? 1.0 : 0.0;
        } else {
            // При росте угла cos уменьшается: наружный порог МЕНЬШЕ внутреннего.
            // Внутри — 1, за конусом — 0, между границами — плавный переход.
            cone = smoothstep(outerCos, innerCos, cosAngle);
        }
        if (cone <= 0.0) {
            continue;
        }
        vec3 spotRadiance = light.color.rgb * light.positionIntensity.w * cone
            / max(distanceSquared, 0.0001);
        result += blinnPhong(N, V, spotDirection, spotRadiance, albedo, specular);
    }
    // Свечение добавляется после всех источников и не зависит от их силы или угла.
    outColor = vec4(result + emission * object.emissiveIntensity, 1.0);
}
