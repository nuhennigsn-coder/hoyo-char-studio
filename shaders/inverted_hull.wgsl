// HoYoverse / Genshin-style Smooth-Normal Inverted Hull Outline Shader
// Extrudes back-faces along welded `smooth_normal` scaled by vertex alpha mask.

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
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    let dist = length(camera.camera_pos.xyz - in.position);
    let dist_scale = clamp(dist * 0.45, 0.5, 2.5);
    // Subtle hand-inked 2D anime brush-stroke variation (0.0 = clean Genshin ink, >0 = sketchy)
    let sketch = npr.params1.w;
    let ink_wave = 1.0 + sketch * (0.55 * sin(in.position.y * 42.0 + in.position.x * 29.0) + 0.45 * cos(in.uv.x * 31.0 - in.uv.y * 23.0));
    let width = npr.params0.w * in.color.a * dist_scale * max(ink_wave, 0.25);
    let extruded = in.position + normalize(in.smooth_normal) * width;
    out.clip_pos = camera.view_proj * vec4<f32>(extruded, 1.0);
    return out;
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(npr.outline_color.rgb, 1.0);
}
