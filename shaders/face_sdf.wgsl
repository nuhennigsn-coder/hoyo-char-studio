// HoYoverse / Genshin-style Face SDF Shader
// Mirrors the horizontal SDF threshold based on light direction relative to head forward/right.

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

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let head_forward = vec3<f32>(0.0, 0.0, 1.0);
    let head_right = vec3<f32>(1.0, 0.0, 0.0);

    let l_xz = normalize(vec3<f32>(npr.light_dir.x, 0.0, npr.light_dir.z) + vec3<f32>(0.0, 0.0, 0.0001));
    let f_dot_l = dot(head_forward, l_xz);
    let r_dot_l = dot(head_right, l_xz);

    // Horizontal UV mirror depending on whether light comes from left or right
    let sdf_u = select(1.0 - in.uv.x, in.uv.x, r_dot_l >= 0.0);

    // Analytical preview SDF (Phase 2 replaces/augments this with baked 16-bit Face SDF texture)
    let cheek_curve = 0.08 * sin((in.uv.y - 0.5) * 3.14159);
    let sdf_value = clamp(sdf_u + cheek_curve, 0.0, 1.0);

    let light_threshold = 1.0 - (f_dot_l * 0.5 + 0.5);
    let softness = max(npr.params0.y, 0.008);
    let lit = smoothstep(light_threshold - softness, light_threshold + softness, sdf_value);

    // Warm nose/cheek SSS edge
    let edge = 1.0 - smoothstep(0.0, softness * 2.2, abs(sdf_value - light_threshold));

    let base_rgb = npr.base_color.rgb * in.color.rgb;
    let shadow_rgb = base_rgb * npr.shadow_color.rgb;
    var color = mix(shadow_rgb, base_rgb, lit);
    color = mix(color, npr.sss_color.rgb * base_rgb, edge * 0.28);

    return vec4<f32>(color, 1.0);
}
