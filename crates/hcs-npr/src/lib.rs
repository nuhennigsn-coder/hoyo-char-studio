use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use hcs_core::{Mesh, NprSettings, ShaderMode, Vertex};
use std::path::Path;
use wgpu::util::DeviceExt;

pub const RAMP_CEL_WGSL: &str = include_str!("../../../shaders/ramp_cel.wgsl");
pub const FACE_SDF_WGSL: &str = include_str!("../../../shaders/face_sdf.wgsl");
pub const INVERTED_HULL_WGSL: &str = include_str!("../../../shaders/inverted_hull.wgsl");
pub const HAIR_ANGEL_RING_WGSL: &str = include_str!("../../../shaders/hair_angel_ring.wgsl");
pub const EYE_PARALLAX_WGSL: &str = include_str!("../../../shaders/eye_parallax.wgsl");
pub const STOCKING_FRESNEL_WGSL: &str = include_str!("../../../shaders/stocking_fresnel.wgsl");
pub const MATCAP_METAL_WGSL: &str = include_str!("../../../shaders/matcap_metal.wgsl");
pub const GEM_VISION_WGSL: &str = include_str!("../../../shaders/gem_vision.wgsl");

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
}

impl CameraUniform {
    pub fn new(view_proj: Mat4, camera_pos: Vec3) -> Self {
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos: [camera_pos.x, camera_pos.y, camera_pos.z, 1.0],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct NprUniform {
    pub light_dir: [f32; 4],
    pub base_color: [f32; 4],
    pub shadow_color: [f32; 4],
    pub sss_color: [f32; 4],
    pub rim_color: [f32; 4],
    pub outline_color: [f32; 4],
    pub params0: [f32; 4],
    pub params1: [f32; 4],
}

impl From<&NprSettings> for NprUniform {
    fn from(s: &NprSettings) -> Self {
        let l = s.light_dir();
        Self {
            light_dir: [l.x, l.y, l.z, 0.0],
            base_color: s.base_color,
            shadow_color: s.shadow_color,
            sss_color: s.sss_color,
            rim_color: s.rim_color,
            outline_color: s.outline_color,
            params0: [
                s.shadow_threshold,
                s.shadow_softness,
                s.rim_power,
                s.outline_width,
            ],
            params1: [
                s.angel_ring_intensity,
                s.angel_ring_offset,
                s.angel_ring_width,
                s.outline_sketchiness,
            ],
        }
    }
}

pub struct GpuMesh {
    pub name: String,
    pub vertex_count: usize,
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_count: u32,
    pub albedo_bind_group: Option<wgpu::BindGroup>,
}

impl GpuMesh {
    pub fn from_mesh(
        device: &wgpu::Device,
        mesh: &Mesh,
        albedo_bind_group: Option<wgpu::BindGroup>,
    ) -> Self {
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("vb_{}", mesh.name)),
            contents: bytemuck::cast_slice(&mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("ib_{}", mesh.name)),
            contents: bytemuck::cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self {
            name: mesh.name.clone(),
            vertex_count: mesh.vertices.len(),
            vertex_buffer,
            index_buffer,
            index_count: mesh.indices.len() as u32,
            albedo_bind_group,
        }
    }
}

/// Decodes raw PNG bytes (e.g. from a `.vlad` `TXTR` chunk) into RGBA8 pixels.
pub fn decode_png_rgba8(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png).ok()?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Some((w, h, rgba.into_raw()))
}

pub fn vertex_buffer_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x3,
        3 => Float32x2,
        4 => Float32x4,
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    }
}

/// Loads a 16-bit binary PGM (`P5`, `maxval=65535`) produced by `blood/sdf-baker`
/// into an RGBA8 linear texture buffer ready for `wgpu`.
pub fn load_pgm16_as_rgba8(path: impl AsRef<Path>) -> Option<(u32, u32, Vec<u8>)> {
    let raw = std::fs::read(path).ok()?;
    let mut i = 0usize;
    let mut tokens = Vec::with_capacity(4);
    while tokens.len() < 4 && i < raw.len() {
        while i < raw.len() && raw[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < raw.len() && raw[i] == b'#' {
            while i < raw.len() && raw[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < raw.len() && !raw[i].is_ascii_whitespace() {
            i += 1;
        }
        if start < i {
            tokens.push(std::str::from_utf8(&raw[start..i]).ok()?.to_string());
        }
    }
    if tokens.len() < 4 || tokens[0] != "P5" {
        return None;
    }
    let w: u32 = tokens[1].parse().ok()?;
    let h: u32 = tokens[2].parse().ok()?;
    let maxval: u32 = tokens[3].parse().ok()?;
    if maxval == 0 || i >= raw.len() {
        return None;
    }
    // Single whitespace byte separates header from binary payload
    let data = &raw[i + 1..];
    let pixel_count = (w * h) as usize;
    let mut rgba = Vec::with_capacity(pixel_count * 4);
    if maxval > 255 {
        if data.len() < pixel_count * 2 {
            return None;
        }
        for p in 0..pixel_count {
            let v16 = u16::from_be_bytes([data[p * 2], data[p * 2 + 1]]) as f32;
            let v8 = ((v16 / maxval as f32) * 255.0).round().clamp(0.0, 255.0) as u8;
            rgba.extend_from_slice(&[v8, v8, v8, 255]);
        }
    } else {
        if data.len() < pixel_count {
            return None;
        }
        for &v8 in &data[..pixel_count] {
            rgba.extend_from_slice(&[v8, v8, v8, 255]);
        }
    }
    Some((w, h, rgba))
}

/// Generates a default HoYoverse-calibrated 256×1 3-Band Shadow Ramp (cool mauve shadow -> warm peach SSS -> soft lit).
pub fn default_shadow_ramp_rgba8() -> (u32, u32, Vec<u8>) {
    let w = 256u32;
    let mut data = Vec::with_capacity((w * 4) as usize);
    for x in 0..w {
        let t = x as f32 / (w - 1) as f32;
        let (r, g, b) = if t < 0.38 {
            // Luminous cool-mauve deep shadow
            (0.18, 0.14, 0.24)
        } else if t < 0.54 {
            // Warm peach/rose SSS terminator band
            let k = (t - 0.38) / 0.16;
            (0.18 + k * 0.78, 0.14 + k * 0.56, 0.24 + k * 0.44)
        } else {
            // Smooth transition into clean porcelain lit plateau
            let k = ((t - 0.54) / 0.16).min(1.0);
            (0.96 + k * 0.04, 0.70 + k * 0.30, 0.68 + k * 0.32)
        };
        data.push((r * 255.0).round() as u8);
        data.push((g * 255.0).round() as u8);
        data.push((b * 255.0).round() as u8);
        data.push(255);
    }
    (w, 1, data)
}

/// Generates a built-in procedural Genshin Face SDF (128×128 RGBA8) used when no external PGM is loaded.
pub fn default_face_sdf_rgba8() -> (u32, u32, Vec<u8>) {
    let size = 128u32;
    let mut data = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        let v = (y as f32 + 0.5) / size as f32;
        let dy = v - 0.50;
        let cheek = 0.09 * (1.0 - (dy * dy * 6.0).clamp(0.0, 1.0));
        let chin = if v > 0.72 { (v - 0.72) * 0.18 } else { 0.0 };
        let forehead = if v < 0.22 { (0.22 - v) * 0.12 } else { 0.0 };
        for x in 0..size {
            let u = (x as f32 + 0.5) / size as f32;
            let nu = (u - 0.52) / 0.10;
            let nv = (v - 0.48) / 0.14;
            let nd2 = nu * nu + nv * nv;
            let nose = if nd2 < 1.0 { 0.055 * (1.0 - nd2) } else { 0.0 };
            let val = (u + cheek - nose - chin - forehead).clamp(0.0, 1.0);
            let b = (val * 255.0).round() as u8;
            data.extend_from_slice(&[b, b, b, 255]);
        }
    }
    (size, size, data)
}

pub struct NprRenderer {
    ramp_cel_pipeline: wgpu::RenderPipeline,
    face_sdf_pipeline: wgpu::RenderPipeline,
    hair_angel_ring_pipeline: wgpu::RenderPipeline,
    eye_parallax_pipeline: wgpu::RenderPipeline,
    eye_through_hair_pipeline: wgpu::RenderPipeline,
    stocking_fresnel_pipeline: wgpu::RenderPipeline,
    matcap_metal_pipeline: wgpu::RenderPipeline,
    gem_vision_pipeline: wgpu::RenderPipeline,
    outline_pipeline: wgpu::RenderPipeline,
    camera_buffer: wgpu::Buffer,
    npr_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    albedo_bgl: wgpu::BindGroupLayout,
    default_albedo_bg: wgpu::BindGroup,
    default_skin_albedo_bg: wgpu::BindGroup,
    depth_view: wgpu::TextureView,
}

impl NprRenderer {
    pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24PlusStencil8;

    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        face_sdf_rgba: Option<(u32, u32, Vec<u8>)>,
    ) -> Self {
        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera_uniform"),
            contents: bytemuck::bytes_of(&CameraUniform::new(Mat4::IDENTITY, Vec3::Z)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let npr_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("npr_uniform"),
            contents: bytemuck::bytes_of(&NprUniform::from(&NprSettings::default())),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (sdf_w, sdf_h, sdf_rgba) = face_sdf_rgba.unwrap_or_else(default_face_sdf_rgba8);
        let face_sdf_view =
            upload_rgba8_texture(device, queue, "face_sdf_tex", sdf_w, sdf_h, &sdf_rgba);

        let (ramp_w, ramp_h, ramp_rgba) = default_shadow_ramp_rgba8();
        let shadow_ramp_view =
            upload_rgba8_texture(device, queue, "shadow_ramp_tex", ramp_w, ramp_h, &ramp_rgba);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("npr_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("npr_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let albedo_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("albedo_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    multisampled: false,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                },
                count: None,
            }],
        });

        let white_view = upload_rgba8_texture(
            device,
            queue,
            "default_white_albedo",
            1,
            1,
            &[255, 255, 255, 255],
        );
        let default_albedo_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("default_albedo_bg"),
            layout: &albedo_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&white_view),
            }],
        });

        let skin_view = upload_rgba8_texture(
            device,
            queue,
            "default_skin_albedo",
            1,
            1,
            &[250, 227, 214, 255],
        );
        let default_skin_albedo_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("default_skin_albedo_bg"),
            layout: &albedo_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&skin_view),
            }],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("npr_bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: npr_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&face_sdf_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&shadow_ramp_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let main_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("npr_main_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout, &albedo_bgl],
            push_constant_ranges: &[],
        });
        let outline_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("npr_outline_pipeline_layout"),
                bind_group_layouts: &[&bind_group_layout],
                push_constant_ranges: &[],
            });

        let ramp_cel_pipeline = create_pipeline(
            device,
            &main_pipeline_layout,
            "ramp_cel",
            RAMP_CEL_WGSL,
            color_format,
            Some(wgpu::Face::Back),
        );
        let face_sdf_pipeline = create_pipeline(
            device,
            &main_pipeline_layout,
            "face_sdf",
            FACE_SDF_WGSL,
            color_format,
            Some(wgpu::Face::Back),
        );
        let hair_angel_ring_pipeline = create_pipeline(
            device,
            &main_pipeline_layout,
            "hair_angel_ring",
            HAIR_ANGEL_RING_WGSL,
            color_format,
            None,
        );
        let eye_parallax_pipeline = create_pipeline(
            device,
            &main_pipeline_layout,
            "eye_parallax",
            EYE_PARALLAX_WGSL,
            color_format,
            Some(wgpu::Face::Back),
        );
        let eye_through_hair_pipeline = create_through_hair_pipeline(
            device,
            &main_pipeline_layout,
            color_format,
        );
        let stocking_fresnel_pipeline = create_pipeline(
            device,
            &main_pipeline_layout,
            "stocking_fresnel",
            STOCKING_FRESNEL_WGSL,
            color_format,
            Some(wgpu::Face::Back),
        );
        let matcap_metal_pipeline = create_pipeline(
            device,
            &main_pipeline_layout,
            "matcap_metal",
            MATCAP_METAL_WGSL,
            color_format,
            Some(wgpu::Face::Back),
        );
        let gem_vision_pipeline = create_pipeline(
            device,
            &main_pipeline_layout,
            "gem_vision",
            GEM_VISION_WGSL,
            color_format,
            Some(wgpu::Face::Back),
        );
        let outline_pipeline = create_pipeline(
            device,
            &outline_pipeline_layout,
            "inverted_hull",
            INVERTED_HULL_WGSL,
            color_format,
            Some(wgpu::Face::Front),
        );

        let depth_view = create_depth_view(device, width.max(1), height.max(1));

        Self {
            ramp_cel_pipeline,
            face_sdf_pipeline,
            hair_angel_ring_pipeline,
            eye_parallax_pipeline,
            eye_through_hair_pipeline,
            stocking_fresnel_pipeline,
            matcap_metal_pipeline,
            gem_vision_pipeline,
            outline_pipeline,
            camera_buffer,
            npr_buffer,
            bind_group,
            albedo_bgl,
            default_albedo_bg,
            default_skin_albedo_bg,
            depth_view,
        }
    }

    pub fn create_albedo_bind_group(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> wgpu::BindGroup {
        let view = upload_rgba8_texture(device, queue, label, width, height, rgba);
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.albedo_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        })
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.depth_view = create_depth_view(device, width.max(1), height.max(1));
    }

    pub fn update_uniforms(
        &self,
        queue: &wgpu::Queue,
        camera: &CameraUniform,
        settings: &NprSettings,
    ) {
        queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(camera));
        let npr = NprUniform::from(settings);
        queue.write_buffer(&self.npr_buffer, 0, bytemuck::bytes_of(&npr));
    }

    pub fn render(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        meshes: &[GpuMesh],
        settings: &NprSettings,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("npr_main_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.11,
                        g: 0.12,
                        b: 0.16,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0),
                    store: wgpu::StoreOp::Store,
                }),
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        pass.set_bind_group(0, &self.bind_group, &[]);

        for mesh in meshes {
            let resolved = settings.mode.resolve_for_mesh(&mesh.name);
            let pipeline = match resolved {
                ShaderMode::FaceSdf => &self.face_sdf_pipeline,
                ShaderMode::HairAngelRing => &self.hair_angel_ring_pipeline,
                ShaderMode::EyeParallax => &self.eye_parallax_pipeline,
                ShaderMode::StockingFresnel => &self.stocking_fresnel_pipeline,
                ShaderMode::MatcapMetal => &self.matcap_metal_pipeline,
                ShaderMode::GemVision => &self.gem_vision_pipeline,
                ShaderMode::RampCel | ShaderMode::Auto => &self.ramp_cel_pipeline,
            };
            let fallback_bg = if is_skin_like_mesh(&mesh.name) {
                &self.default_skin_albedo_bg
            } else {
                &self.default_albedo_bg
            };
            let albedo_bg = mesh.albedo_bind_group.as_ref().unwrap_or(fallback_bg);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(1, albedo_bg, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }

        // Genshin Through-Hair Eyes pass: softly draw eyes where occluded behind front bangs
        if settings.through_hair_eyes {
            pass.set_pipeline(&self.eye_through_hair_pipeline);
            for mesh in meshes {
                if settings.mode.resolve_for_mesh(&mesh.name) == ShaderMode::EyeParallax {
                    let albedo_bg = mesh
                        .albedo_bind_group
                        .as_ref()
                        .unwrap_or(&self.default_albedo_bg);
                    pass.set_bind_group(1, albedo_bg, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
        }

        if settings.outline_enabled && settings.outline_width > 0.0 {
            pass.set_pipeline(&self.outline_pipeline);
            for mesh in meshes {
                if should_skip_outline(&mesh.name, mesh.vertex_count, settings.mode) {
                    continue;
                }
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            }
        }
    }

    /// Renders a single frame offscreen into a PNG file (for headless AI visual QA turntables).
    pub fn render_offscreen_png(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
        meshes: &[GpuMesh],
        settings: &NprSettings,
        out_path: impl AsRef<Path>,
    ) -> Result<(), String> {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_color"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded_bpr = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let buf_size = (padded_bpr * height) as u64;

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen_staging"),
            size: buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("offscreen_encoder"),
        });
        self.render(&mut encoder, &view, meshes, settings);
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &staging,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("{e:?}"))?;

        let mapped = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height as usize {
            let start = row * padded_bpr as usize;
            pixels.extend_from_slice(&mapped[start..start + unpadded_bpr as usize]);
        }
        drop(mapped);
        staging.unmap();

        image::save_buffer(
            out_path,
            &pixels,
            width,
            height,
            image::ColorType::Rgba8,
        )
        .map_err(|e| e.to_string())
    }
}

/// Downsamples a supersampled PNG on disk to `(target_w, target_h)` using Lanczos3 for crisp 2x SSAA.
pub fn downsample_png_lanczos(path: &Path, target_w: u32, target_h: u32) -> Result<(), String> {
    let img = image::open(path).map_err(|e| e.to_string())?;
    let resized = img.resize_exact(target_w, target_h, image::imageops::FilterType::Lanczos3);
    resized.save(path).map_err(|e| e.to_string())
}

fn is_skin_like_mesh(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l == "uv_sphere"
        || l.contains("body")
        || l.contains("skin")
        || l.contains("face")
        || l.contains("head")
        || l.contains("hoyo_expert")
        || l.contains("hoyo_gothic")
        || name.contains('体')
        || name.contains('肌')
        || name.contains('颜')
        || name.contains('顔')
        || name.contains('脸')
        || name.contains('面')
}

fn should_skip_outline(name: &str, vertex_count: usize, mode: ShaderMode) -> bool {
    let resolved = mode.resolve_for_mesh(name);
    if resolved == ShaderMode::EyeParallax {
        return true;
    }
    // Micro-strips (< 150 verts) on FaceSdf are inner eye-socket rims or blush decals, not head shells
    if resolved == ShaderMode::FaceSdf && vertex_count < 150 {
        return true;
    }
    let l = name.to_ascii_lowercase();
    l.contains("mouth")
        || l.contains("teeth")
        || l.contains("tongue")
        || l.contains("sclera")
        || name.contains('口')
        || name.contains('舌')
        || name.contains('齿')
        || name.contains("白目")
        || name.contains("眼白")
        || name.contains("二重")
}

fn create_through_hair_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    color_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("eye_through_hair"),
        source: wgpu::ShaderSource::Wgsl(EYE_PARALLAX_WGSL.into()),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("eye_through_hair"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: "vs_main",
            buffers: &[vertex_buffer_layout()],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: "fs_through_hair",
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: NprRenderer::DEPTH_FORMAT,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::Greater,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn upload_rgba8_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        size,
    );
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn create_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    label: &str,
    wgsl_source: &str,
    color_format: wgpu::TextureFormat,
    cull_mode: Option<wgpu::Face>,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl_source.into()),
    });

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: "vs_main",
            buffers: &[vertex_buffer_layout()],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: "fs_main",
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: NprRenderer::DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth_texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: NprRenderer::DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_sizes_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<CameraUniform>() % 16, 0);
        assert_eq!(std::mem::size_of::<NprUniform>() % 16, 0);
    }

    #[test]
    fn all_wgsl_sources_are_non_empty() {
        assert!(RAMP_CEL_WGSL.contains("fn fs_main"));
        assert!(FACE_SDF_WGSL.contains("fn fs_main"));
        assert!(INVERTED_HULL_WGSL.contains("fn fs_main"));
        assert!(HAIR_ANGEL_RING_WGSL.contains("fn fs_main"));
    }

    #[test]
    fn default_ramp_and_sdf_textures_have_valid_sizes() {
        let (rw, rh, rdata) = default_shadow_ramp_rgba8();
        assert_eq!(rdata.len(), (rw * rh * 4) as usize);
        let (sw, sh, sdata) = default_face_sdf_rgba8();
        assert_eq!(sdata.len(), (sw * sh * 4) as usize);
    }
}
