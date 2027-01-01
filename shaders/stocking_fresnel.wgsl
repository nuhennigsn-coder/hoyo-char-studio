// HoYoverse / Genshin-style Translucent Stocking Fresnel Shader
// Center facing the camera reveals warm skin through the fabric; grazing edges darken to rich stocking denier.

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

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let l = normalize(npr.light_dir.xyz);
    let v = normalize(camera.camera_pos.xyz - in.world_pos);

    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let denier_edge = pow(1.0 - ndotv, 1.65);

    let albedo = textureSample(albedo_tex, npr_sampler, in.uv).rgb;
    let skin_through = npr.base_color.rgb * vec3<f32>(0.96, 0.84, 0.78);
    let stocking_dark = albedo * npr.shadow_color.rgb * 0.42;

    // Translucent blend: warm skin at center, dense stocking at silhouette
    var color = mix(skin_through * albedo, stocking_dark, smoothstep(0.12, 0.85, denier_edge));

    // Cel shadow ramp modulation
    let half_lambert = dot(n, l) * 0.5 + 0.5;
    let ramp_u = clamp((half_lambert - npr.params0.x) / (max(npr.params0.y, 0.004) * 6.0) + 0.5, 0.01, 0.99);
    let ramp = textureSample(shadow_ramp_tex, npr_sampler, vec2<f32>(ramp_u, 0.5)).rgb;
    color *= mix(vec3<f32>(0.68, 0.62, 0.72), vec3<f32>(1.0), ramp);

    // Subtle silk sheen along the grazing edge
    let sheen = pow(1.0 - ndotv, max(npr.params0.z, 2.0)) * smoothstep(-0.1, 0.4, dot(n, l));
    color += npr.rim_color.rgb * sheen * 0.22;

    return vec4<f32>(color, 1.0);
}
