// HoYoverse / Genshin-style Ramp Cel Shader (Body & Cloth)
// Features: Half-Lambert stepped cel ramp, warm SSS terminator band, and Fresnel rim light.

struct CameraUniform {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
};

struct NprUniform {
    light_dir: vec4<f32>,      // xyz = normalized light dir, w = unused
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

    let ndotl = dot(n, l);
    let half_lambert = ndotl * 0.5 + 0.5;

    let threshold = npr.params0.x;
    let softness = max(npr.params0.y, 0.001);

    // Main cel shadow transition
    let lit = smoothstep(threshold - softness, threshold + softness, half_lambert);

    // Warm SSS terminator band right along the shadow edge
    let band_dist = abs(half_lambert - threshold);
    let sss_band = (1.0 - smoothstep(0.0, softness * 2.4, band_dist)) * 0.35;

    let base_rgb = npr.base_color.rgb * in.color.rgb;
    let shadow_rgb = base_rgb * npr.shadow_color.rgb;
    var color = mix(shadow_rgb, base_rgb, lit);
    color = mix(color, npr.sss_color.rgb * base_rgb, sss_band);

    // Stylized silhouette rim light (stronger on the lit side)
    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let fresnel = pow(1.0 - ndotv, max(npr.params0.z, 1.0));
    let rim_mask = smoothstep(0.45, 0.65, fresnel) * smoothstep(-0.2, 0.4, ndotl);
    color += npr.rim_color.rgb * rim_mask * 0.35;

    return vec4<f32>(color, 1.0);
}
