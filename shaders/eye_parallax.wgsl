// HoYoverse / Genshin-style Eye Parallax & Through-Hair Brow/Lash Shader (Linear sRGB + ACES Filmic)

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

fn shade_eye(in: VertexOut) -> vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(camera.camera_pos.xyz - in.world_pos);
    let l = normalize(npr.light_dir.xyz);

    // Subtle atlas-safe concave iris parallax offset along view tangent
    let parallax = vec2<f32>(v.x - n.x, -(v.y - n.y)) * 0.0028;
    let iris_uv = clamp(in.uv + parallax, vec2<f32>(0.002), vec2<f32>(0.998));

    let tex_rgba = textureSample(albedo_tex, npr_sampler, iris_uv);
    if (tex_rgba.a < 0.15) {
        discard;
    }

    // Genshin eyes stay luminous ("_EyeAlwaysLit") with true linear texture colors
    let albedo = srgb_to_linear(tex_rgba.rgb);
    let lid_shade = mix(0.95, 1.03, smoothstep(0.15, 0.80, in.uv.y));
    var color = albedo * srgb_to_linear(npr.base_color.rgb) * srgb_to_linear(in.color.rgb) * lid_shade;

    // Lower-iris concave caustic glow
    let caustic = smoothstep(0.55, 0.90, in.uv.y) * (0.12 + 0.08 * clamp(dot(n, l), 0.0, 1.0));
    color += albedo * srgb_to_linear(npr.rim_color.rgb) * caustic;

    // Crisp anime specular catchlight
    let h = normalize(l + v);
    let spec_main = smoothstep(0.988, 0.996, clamp(dot(n, h), 0.0, 1.0));
    color += vec3<f32>(1.0, 0.99, 0.97) * spec_main * 0.45;

    color = aces_filmic(color * 1.08);
    return vec4<f32>(color, 1.0);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return shade_eye(in);
}

@fragment
fn fs_through_hair(in: VertexOut) -> @location(0) vec4<f32> {
    let lit = shade_eye(in);
    return vec4<f32>(lit.rgb, 0.36);
}
