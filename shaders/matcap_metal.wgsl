// HoYo Character Studio — 5-Star Genshin / Endfield Anisotropic MatCap Metal Shader.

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
    // Warm Genshin gold / brushed armor base tint
    let metal_tint = albedo * mix(vec3<f32>(0.92, 0.78, 0.48), npr.base_color.rgb, 0.35) * in.color.rgb;

    // Stylized spherical MatCap band (dark horizon groove + crisp sky highlight)
    let r = reflect(-v, n);
    let matcap_band = smoothstep(-0.15, 0.35, r.y) * 0.65 + smoothstep(0.55, 0.85, r.y) * 0.55;
    let groove = 1.0 - smoothstep(0.0, 0.22, abs(r.y + 0.08));

    // Crisp Blinn-Phong cel specular
    let ndoth = max(dot(n, h), 0.0);
    let spec = smoothstep(0.84, 0.90, pow(ndoth, 24.0)) * 0.85;

    // Edge Fresnel metallic glint
    let fresnel = pow(1.0 - max(dot(n, v), 0.0), 3.0);
    let color = metal_tint * (0.35 + matcap_band - groove * 0.28)
        + npr.rim_color.rgb * (spec + fresnel * 0.45);

    return vec4<f32>(color, 1.0);
}
