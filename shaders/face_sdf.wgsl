// HoYoverse / Genshin-style Face SDF Shader (Linear sRGB + ACES Filmic)
// Samples a 16-bit/8-bit linear Face SDF texture with horizontal UV mirroring
// based on light direction relative to head forward/right, plus warm SSS edge & rim light.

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
    params0: vec4<f32>,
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
    let head_forward = vec3<f32>(0.0, 0.0, 1.0);
    let head_right = vec3<f32>(1.0, 0.0, 0.0);

    let l_xz = normalize(vec3<f32>(npr.light_dir.x, 0.0, npr.light_dir.z) + vec3<f32>(0.0, 0.0, 0.0001));
    let f_dot_l = dot(head_forward, l_xz);
    let r_dot_l = dot(head_right, l_xz);

    // Horizontal UV mirror depending on whether light comes from left or right
    let sdf_uv = vec2<f32>(select(1.0 - in.uv.x, in.uv.x, r_dot_l >= 0.0), in.uv.y);
    let sdf_value = textureSample(face_sdf_tex, npr_sampler, sdf_uv).r;

    let light_threshold = 1.0 - (f_dot_l * 0.5 + 0.5);
    let softness = max(npr.params0.y, 0.012);
    let lit = smoothstep(light_threshold - softness, light_threshold + softness, sdf_value);

    // Warm nose/cheek SSS edge
    let edge = 1.0 - smoothstep(0.0, softness * 2.8, abs(sdf_value - light_threshold));

    let tex_rgba = textureSample(albedo_tex, npr_sampler, in.uv);
    if (tex_rgba.a < 0.15) {
        discard;
    }
    let albedo = srgb_to_linear(tex_rgba.rgb);
    let base_lin = albedo * srgb_to_linear(npr.base_color.rgb) * srgb_to_linear(in.color.rgb);
    let shadow_lin = base_lin * srgb_to_linear(npr.shadow_color.rgb) * vec3<f32>(0.88, 0.80, 0.86);
    var color = mix(shadow_lin, base_lin, lit);
    color = mix(color, srgb_to_linear(npr.sss_color.rgb) * base_lin * 1.12, edge * 0.32);

    // Soft anime face rim light
    let n = normalize(in.world_normal);
    let v = normalize(camera.camera_pos.xyz - in.world_pos);
    let fresnel = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), max(npr.params0.z, 3.0));
    let rim = smoothstep(0.60, 0.82, fresnel) * lit;
    color += srgb_to_linear(npr.rim_color.rgb) * rim * 0.20;

    color = aces_filmic(color * 1.12);
    return vec4<f32>(color, 1.0);
}
