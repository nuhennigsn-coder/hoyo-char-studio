// HoYoverse / Genshin-style Hair Angel Ring Shader
// Combines Ramp Cel shading with an anisotropic view-coupled Angel Ring highlight band.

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
    let n = normalize(in.world_normal);
    let l = normalize(npr.light_dir.xyz);
    let v = normalize(camera.camera_pos.xyz - in.world_pos);
    let h = normalize(l + v);

    let half_lambert = dot(n, l) * 0.5 + 0.5;
    let threshold = npr.params0.x;
    let softness = max(npr.params0.y, 0.001);
    let lit = smoothstep(threshold - softness, threshold + softness, half_lambert);

    let base_rgb = npr.base_color.rgb * in.color.rgb;
    let shadow_rgb = base_rgb * npr.shadow_color.rgb;
    var color = mix(shadow_rgb, base_rgb, lit);

    // Anisotropic Angel Ring highlight band driven by half-vector vertical alignment & strand ripple
    let ring_intensity = npr.params1.x;
    let ring_offset = npr.params1.y;
    let ring_width = max(npr.params1.z, 0.01);

    let strand_wave = 0.04 * sin(in.uv.x * 48.0) + 0.02 * cos(in.uv.x * 96.0);
    let band_coord = abs((n.y - h.y * 0.35) - ring_offset + strand_wave);
    let ring_mask = (1.0 - smoothstep(ring_width * 0.4, ring_width, band_coord)) * smoothstep(-0.1, 0.35, dot(n, l));

    color += npr.rim_color.rgb * ring_mask * ring_intensity;

    return vec4<f32>(color, 1.0);
}
