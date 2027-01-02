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

    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let denier_edge = pow(1.0 - ndotv, 1.45);

    let tex_rgba = textureSample(albedo_tex, npr_sampler, in.uv);
    if (tex_rgba.a < 0.15) {
        discard;
    }
    let albedo_lin = srgb_to_linear(tex_rgba.rgb);
    let fabric_dye = albedo_lin * srgb_to_linear(in.color.rgb) * srgb_to_linear(npr.base_color.rgb);
    let warm_skin_lin = srgb_to_linear(vec3<f32>(0.96, 0.83, 0.77));

    // Sheer anime nylon blend: warm skin glowing subtly through dark denier at center, dense silk at grazing rim
    let center_sheer = mix(fabric_dye, warm_skin_lin, 0.34);
    let edge_dense = fabric_dye * 0.62;
    var color = mix(center_sheer, edge_dense, smoothstep(0.08, 0.82, denier_edge));

    // Opaque elastic/lace top cuff band along top 4.5% of thigh-high stocking (uv.y near 0)
    let cuff_mask = 1.0 - smoothstep(0.036, 0.048, in.uv.y);
    color = mix(color, fabric_dye * 0.55, cuff_mask);

    // Cel shadow ramp modulation
    let half_lambert = dot(n, l) * 0.5 + 0.5;
    let ramp_u = clamp((half_lambert - npr.params0.x) / (max(npr.params0.y, 0.008) * 5.0) + 0.5, 0.01, 0.99);
    let ramp = srgb_to_linear(textureSample(shadow_ramp_tex, npr_sampler, vec2<f32>(ramp_u, 0.5)).rgb);
    let shadow_tint = srgb_to_linear(npr.shadow_color.rgb) * vec3<f32>(0.78, 0.70, 0.82);
    color *= mix(shadow_tint, vec3<f32>(1.0), ramp);

    // Subtle anisotropic silk sheen along lit thigh/calf contour
    let h = normalize(l + v);
    let silk_spec = pow(clamp(dot(n, h), 0.0, 1.0), 22.0) * 0.09;
    let rim_sheen = pow(1.0 - ndotv, max(npr.params0.z, 2.5)) * smoothstep(-0.1, 0.45, dot(n, l));
    color += srgb_to_linear(npr.rim_color.rgb) * (rim_sheen * 0.14 + silk_spec);

    color = aces_filmic(color * 1.12);
    return vec4<f32>(color, 1.0);
}
