// HoYo Character Studio — 5-Star Genshin Vision / Crystal Gem Shader (Inner Glow + Fresnel).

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
@group(0) @binding(2) var shadow_ramp_tex: texture_2d<f32>;
@group(0) @binding(3) var face_sdf_tex: texture_2d<f32>;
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

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let l = normalize(npr.light_dir.xyz);
    let v = normalize(camera.camera_pos.xyz - in.world_pos);
    let h = normalize(l + v);

    let albedo = textureSample(albedo_tex, npr_sampler, in.uv).rgb;
    let gem_core = albedo * npr.base_color.rgb * in.color.rgb;

    // Deep crystal center + bright refracted rim
    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let fresnel = pow(1.0 - ndotv, 2.5);
    let inner_glow = pow(ndotv, 1.6) * 0.45;
    let sparkle = smoothstep(0.92, 0.97, pow(max(dot(n, h), 0.0), 48.0)) * 1.1;

    let color = gem_core * (0.55 + inner_glow)
        + mix(gem_core, npr.rim_color.rgb, 0.65) * fresnel * 0.85
        + vec3<f32>(1.0, 1.0, 1.0) * sparkle;

    return vec4<f32>(color, 1.0);
}
