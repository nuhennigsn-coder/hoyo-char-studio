// HoYoverse / Genshin-style Ramp Cel Shader (Body & Cloth)
// Features: Shadow Ramp texture lookup, warm SSS terminator band, stepped specular, and Fresnel rim light.

struct CameraUniform {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
};

struct NprUniform {
    light_dir: vec4<f32>,
    base_color: vec4<f32>,
    shadow_color: vec4<f32>,
    sss_color: vec4<f32>,
    rim_color: vec4<f32>,
    outline_color: vec4<f32>,
    // x = shadow_threshold, y = shadow_softness, z = rim_power, w = outline_width
    params0: vec4<f32>,
    // x = angel_ring_intensity, y = angel_ring_offset, z = angel_ring_width, w = unused
    params1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var<uniform> npr: NprUniform;
@group(0) @binding(2) var face_sdf_tex: texture_2d<f32>;
@group(0) @binding(3) var shadow_ramp_tex: texture_2d<f32>;
@group(0) @binding(4) var npr_sampler: sampler;
@group(1) @binding(0) var albedo_tex: texture_2d<f32>;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) smooth_normal: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) color: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    out.clip_pos = camera.view_proj * vec4<f32>(in.position, 1.0);
    out.world_pos = in.position;
    out.world_normal = normalize(in.normal);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let l = normalize(npr.light_dir.xyz);
    let v = normalize(camera.camera_pos.xyz - in.world_pos);

    let ndotl = dot(n, l);
    let half_lambert = ndotl * 0.5 + 0.5;

    // 1. Sample 3-band HoYoverse Shadow Ramp with crisp cel-shading separation
    let threshold = npr.params0.x + 0.06;
    let softness = max(npr.params0.y, 0.012);
    let ramp_u = clamp((half_lambert - threshold) / (softness * 5.0) + 0.5, 0.01, 0.99);
    let ramp_sample = srgb_to_linear(textureSample(shadow_ramp_tex, npr_sampler, vec2<f32>(ramp_u, 0.5)).rgb);

    // 2. Proper linear-space albedo & warm skin/shadow tints (fixes washed-out double-gamma!)
    let tex_rgba = textureSample(albedo_tex, npr_sampler, in.uv);
    if (tex_rgba.a < 0.15) {
        discard;
    }
    let albedo = srgb_to_linear(tex_rgba.rgb);
    let base_lin = albedo * srgb_to_linear(npr.base_color.rgb) * srgb_to_linear(in.color.rgb);
    let shadow_lin = srgb_to_linear(npr.shadow_color.rgb) * vec3<f32>(0.78, 0.68, 0.76);
    let sss_lin = srgb_to_linear(npr.sss_color.rgb);

    // 3. Rich 3D cel shading + subtle Lambertian form gradient so anatomy reads crisply
    let form_shade = mix(0.86, 1.04, clamp(half_lambert, 0.0, 1.0));
    let lit_color = base_lin * mix(shadow_lin, vec3<f32>(1.0), ramp_sample) * form_shade;

    // 4. Warm peach/rose SSS terminator right along the cel shadow boundary
    let sss_band = 1.0 - smoothstep(0.0, softness * 3.2, abs(half_lambert - threshold));
    var color = mix(lit_color, base_lin * sss_lin * 1.15, sss_band * 0.42);

    // 5. Delicate anime silhouette rim light
    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let fresnel = pow(1.0 - ndotv, max(npr.params0.z, 3.0));
    let rim_mask = smoothstep(0.58, 0.80, fresnel) * smoothstep(-0.1, 0.45, ndotl);
    color += srgb_to_linear(npr.rim_color.rgb) * rim_mask * 0.25;

    // 6. ACES Filmic tone-mapping
    color = aces_filmic(color * 1.15);

    return vec4<f32>(color, 1.0);
}
