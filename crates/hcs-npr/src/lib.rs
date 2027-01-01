use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use hcs_core::{Mesh, NprSettings, ShaderMode, Vertex};
use wgpu::util::DeviceExt;

pub const RAMP_CEL_WGSL: &str = include_str!("../../../shaders/ramp_cel.wgsl");
pub const FACE_SDF_WGSL: &str = include_str!("../../../shaders/face_sdf.wgsl");
pub const INVERTED_HULL_WGSL: &str = include_str!("../../../shaders/inverted_hull.wgsl");
pub const HAIR_ANGEL_RING_WGSL: &str = include_str!("../../../shaders/hair_angel_ring.wgsl");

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
                0.0,
            ],
        }
    }
}

pub struct GpuMesh {
    pub name: String,
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_count: u32,
}

impl GpuMesh {
    pub fn from_mesh(device: &wgpu::Device, mesh: &Mesh) -> Self {
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("vb_{}", mesh.name)),
            contents: bytemuck::cast_slice(&mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("ib_{}", mesh.name)),
            contents: bytemuck::cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self {
            name: mesh.name.clone(),
            vertex_buffer,
            index_buffer,
            index_count: mesh.indices.len() as u32,
        }
    }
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

pub struct NprRenderer {
    ramp_cel_pipeline: wgpu::RenderPipeline,
    face_sdf_pipeline: wgpu::RenderPipeline,
    hair_angel_ring_pipeline: wgpu::RenderPipeline,
    outline_pipeline: wgpu::RenderPipeline,
    camera_buffer: wgpu::Buffer,
    npr_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    depth_view: wgpu::TextureView,
}

impl NprRenderer {
    pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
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
            ],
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
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("npr_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let ramp_cel_pipeline = create_pipeline(
            device,
            &pipeline_layout,
            "ramp_cel",
            RAMP_CEL_WGSL,
            color_format,
            Some(wgpu::Face::Back),
        );
        let face_sdf_pipeline = create_pipeline(
            device,
            &pipeline_layout,
            "face_sdf",
            FACE_SDF_WGSL,
            color_format,
            Some(wgpu::Face::Back),
        );
        let hair_angel_ring_pipeline = create_pipeline(
            device,
            &pipeline_layout,
            "hair_angel_ring",
            HAIR_ANGEL_RING_WGSL,
            color_format,
            Some(wgpu::Face::Back),
        );
        let outline_pipeline = create_pipeline(
            device,
            &pipeline_layout,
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
            outline_pipeline,
            camera_buffer,
            npr_buffer,
            bind_group,
            depth_view,
        }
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
        let main_pipeline = match settings.mode {
            ShaderMode::RampCel => &self.ramp_cel_pipeline,
            ShaderMode::FaceSdf => &self.face_sdf_pipeline,
            ShaderMode::HairAngelRing => &self.hair_angel_ring_pipeline,
        };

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
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        pass.set_bind_group(0, &self.bind_group, &[]);

        pass.set_pipeline(main_pipeline);
        for mesh in meshes {
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }

        if settings.outline_enabled && settings.outline_width > 0.0 {
            pass.set_pipeline(&self.outline_pipeline);
            for mesh in meshes {
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            }
        }
    }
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
}
