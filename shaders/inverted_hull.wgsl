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
    @location(0) ndotv: f32,
};

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    let to_cam = camera.camera_pos.xyz - in.position;
    let dist = length(to_cam);
    let view_dir = to_cam / max(dist, 0.0001);
    let sn = normalize(in.smooth_normal);
    out.ndotv = dot(sn, view_dir);

    let dist_scale = clamp(dist * 0.42, 0.35, 2.2);
    let sketch = npr.params1.w;
    let ink_wave = 1.0 + sketch * (0.55 * sin(in.position.y * 42.0 + in.position.x * 29.0) + 0.45 * cos(in.uv.x * 31.0 - in.uv.y * 23.0));
    let width = npr.params0.w * in.color.a * dist_scale * max(ink_wave, 0.25);
    let extruded = in.position + sn * width;
    out.clip_pos = camera.view_proj * vec4<f32>(extruded, 1.0);
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // Prevent open single-sided shells (face masks, skirt hems, collars) from flooding dark ink when viewed from behind
    if (in.ndotv < -0.45) {
        discard;
    }
    return vec4<f32>(srgb_to_linear(npr.outline_color.rgb), 1.0);
}
