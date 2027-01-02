// HoYoverse / Genshin-style Hair Angel Ring Shader (Linear sRGB + ACES Filmic + Backface Inner-Lining)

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
fn fs_main(in: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let raw_n = normalize(in.world_normal);
    let n = select(-raw_n, raw_n, is_front);
    let l = normalize(npr.light_dir.xyz);
    let v = normalize(camera.camera_pos.xyz - in.world_pos);
    let h = normalize(l + v);

    let ndotl = dot(n, l);
    let half_lambert = ndotl * 0.5 + 0.5;
    let threshold = npr.params0.x;
    let softness = max(npr.params0.y, 0.010);
    let ramp_u = clamp((half_lambert - threshold) / (softness * 5.5) + 0.5, 0.01, 0.99);
    let ramp_sample = srgb_to_linear(textureSample(shadow_ramp_tex, npr_sampler, vec2<f32>(ramp_u, 0.5)).rgb);

    let tex_rgba = textureSample(albedo_tex, npr_sampler, in.uv);
    if (tex_rgba.a < 0.15) {
        discard;
    }
    let albedo = srgb_to_linear(tex_rgba.rgb);
    let base_lin = albedo * srgb_to_linear(npr.base_color.rgb) * srgb_to_linear(in.color.rgb);
    let shadow_lin = srgb_to_linear(npr.shadow_color.rgb) * vec3<f32>(0.78, 0.72, 0.86);
    var color = base_lin * mix(shadow_lin, vec3<f32>(1.0), ramp_sample);

    // 2AM / HSR / Endfield Hair Inner-Lining: back-facing hair cards get a darker, richer inner tint
    if (!is_front) {
        let inner_tint = aces_filmic(mix(base_lin * shadow_lin * 0.65, base_lin * 0.52, 0.35) * 1.1);
        return vec4<f32>(inner_tint, 1.0);
    }

    // Dual-band Genshin Angel Ring: crisp primary highlight + soft secondary halo
    let ring_intensity = npr.params1.x;
    let ring_offset = npr.params1.y;
    let ring_width = max(npr.params1.z, 0.01);

    let strand_wave = 0.035 * sin(in.uv.x * 52.0) + 0.018 * cos(in.uv.x * 104.0);
    let band_coord = abs((n.y - h.y * 0.32) - ring_offset + strand_wave);
    let lit_gate = smoothstep(-0.1, 0.35, ndotl);

    let primary_ring = (1.0 - smoothstep(ring_width * 0.35, ring_width * 0.75, band_coord)) * lit_gate;
    let secondary_sheen = (1.0 - smoothstep(ring_width * 0.8, ring_width * 1.9, band_coord)) * lit_gate * 0.30;

    let rim_lin = srgb_to_linear(npr.rim_color.rgb);
    color += mix(base_lin, rim_lin, 0.65) * (primary_ring + secondary_sheen) * ring_intensity * 0.65;

    // Hair silhouette rim
    let fresnel = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), max(npr.params0.z, 2.5));
    let rim = smoothstep(0.55, 0.76, fresnel) * lit_gate;
    color += rim_lin * rim * 0.22;

    color = aces_filmic(color * 1.12);
    return vec4<f32>(color, 1.0);
}
