// HoYoverse / Genshin-style Hair Angel Ring Shader
// Combines Shadow Ramp cel shading with a dual-band anisotropic Angel Ring highlight and rim light.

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
fn fs_main(in: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let raw_n = normalize(in.world_normal);
    let n = select(-raw_n, raw_n, is_front);
    let l = normalize(npr.light_dir.xyz);
    let v = normalize(camera.camera_pos.xyz - in.world_pos);
    let h = normalize(l + v);

    let ndotl = dot(n, l);
    let half_lambert = ndotl * 0.5 + 0.5;
    let threshold = npr.params0.x;
    let softness = max(npr.params0.y, 0.004);
    let ramp_u = clamp((half_lambert - threshold) / (softness * 6.0) + 0.5, 0.01, 0.99);
    let ramp_sample = textureSample(shadow_ramp_tex, npr_sampler, vec2<f32>(ramp_u, 0.5)).rgb;

    let albedo = textureSample(albedo_tex, npr_sampler, in.uv).rgb;
    let base_rgb = albedo * npr.base_color.rgb * in.color.rgb;
    var color = base_rgb * mix(npr.shadow_color.rgb, vec3<f32>(1.0), ramp_sample);

    // 2AM / HSR / Endfield Hair Inner-Lining: back-facing hair cards get a darker, richer inner tint
    if (!is_front) {
        let inner_tint = mix(npr.shadow_color.rgb * 0.72, base_rgb * 0.55, 0.35);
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

    color += npr.rim_color.rgb * (primary_ring + secondary_sheen) * ring_intensity;

    // Hair silhouette rim
    let fresnel = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), max(npr.params0.z, 1.0));
    let rim = smoothstep(0.50, 0.72, fresnel) * lit_gate;
    color += npr.rim_color.rgb * rim * 0.28;

    return vec4<f32>(color, 1.0);
}
