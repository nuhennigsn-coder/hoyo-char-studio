mod camera;

use anyhow::Result;
use camera::OrbitCamera;
use clap::Parser;
use glam::Vec3;
use hcs_core::{Mesh, NprSettings, ShaderMode};
use hcs_npr::{CameraUniform, GpuMesh, NprRenderer};
use std::path::PathBuf;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

#[derive(Parser, Debug)]
#[command(
    name = "hcs-app",
    about = "HoYo Character Studio — Genshin/HoYoverse-style NPR 3D viewport"
)]
struct Cli {
    /// Optional path to a .vlad, .pmx, .obj, .gltf, or .glb character mesh
    #[arg(short, long)]
    mesh: Option<PathBuf>,

    /// Normalize loaded mesh height to target meters (e.g. 1.68)
    #[arg(long)]
    normalize_height: Option<f32>,

    /// Export loaded mesh(es) into a native .vlad v1 binary file and exit
    #[arg(long)]
    export_vlad: Option<PathBuf>,

    /// Optional 16-bit PGM Face SDF map baked by blood/sdf-baker
    #[arg(long)]
    face_sdf: Option<PathBuf>,

    /// Headless inspection mode: load mesh, print stats, and exit
    #[arg(long)]
    inspect: bool,

    /// Export loaded mesh(es) into a standard binary glTF 2.0 (.glb) file and exit
    #[arg(long)]
    export_glb: Option<PathBuf>,

    /// Export loaded mesh(es) into a VRM 1.0 (.vrm) avatar with MToon 1.0 materials and exit
    #[arg(long)]
    export_vrm: Option<PathBuf>,

    /// Canonical Genshin archetype preset (tall_female, medium_female, short_female, tall_male, medium_male)
    #[arg(long)]
    preset: Option<String>,

    /// Native Rust organic body sculptor preset (tall_female, medium_female, short_female, short_curvy, tall_curvy, athletic_slim, tall_slender)
    #[arg(long)]
    body_preset: Option<String>,

    /// Native Rust organic face sculptor preset (genshin_classic, hsr_elegant, chibi_petite, cool_sharp, anime_male)
    #[arg(long)]
    face_preset: Option<String>,

    /// Graft a multi-part Genshin head .vlad (with eyes, hair, textures & Shape Keys) seamlessly onto the body neck
    #[arg(long)]
    graft_head: Option<PathBuf>,

    /// Tailor a 0.00mm-clipping Genshin outfit directly onto the sculpted body (cryo_fontaine, pyro_crimson, electro_violet, gothic_noir)
    #[arg(long)]
    outfit_preset: Option<String>,

    /// Camera framing mode for --render-turntable: "full" (full body) or "portrait" (head/face closeup)
    #[arg(long, default_value = "full")]
    camera_mode: String,

    /// Run BVH skin-vs-cloth clipping QA detector and exit
    #[arg(long)]
    qa_clip: bool,

    /// Auto-repair detected skin-vs-cloth clipping via smooth-normal pushout and save to .vlad
    #[arg(long)]
    qa_fix_clip: Option<PathBuf>,

    /// Run 6-pose anatomical stress-test QA suite (A-Pose, T-Pose, Overhead, Deep Squat, High Kick, Torso Twist) and output JSON
    #[arg(long)]
    qa_stress_poses: bool,

    /// Remove skin triangles completely occluded behind opaque clothing and save optimized .vlad
    #[arg(long)]
    qa_cull_skin: Option<PathBuf>,

    /// Analyze triangle density across focal zones (face/eyes, hair, cloth, body) and output JSON
    #[arg(long)]
    qa_focal_budget: bool,

    /// Proximity radius in millimeters for --qa-clip / --qa-stress-poses (default: 15.0 mm)
    #[arg(long, default_value_t = 15.0)]
    qa_margin_mm: f32,

    /// Headless offscreen turntable render into PNGs in the target directory (for AI visual QA)
    #[arg(long)]
    render_turntable: Option<PathBuf>,

    /// Number of turntable angles for --render-turntable (default: 4)
    #[arg(long, default_value_t = 4)]
    angles: u32,

    /// Output PNG width for --render-turntable
    #[arg(long, default_value_t = 768)]
    width: u32,

    /// Output PNG height for --render-turntable
    #[arg(long, default_value_t = 1024)]
    height: u32,
}

fn load_initial_scene(
    cli: &Cli,
) -> Result<(Vec<Mesh>, Vec<hcs_core::MorphTarget>, Vec<hcs_io::VladTexture>)> {
    let (mut meshes, mut morphs, mut textures) = match &cli.mesh {
        Some(path) => {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            if ext == "vlad" {
                let doc = hcs_io::read_vlad(path)?;
                (doc.meshes, doc.morphs, doc.textures)
            } else if ext == "pmx" {
                let doc = hcs_io::load_pmx_document(path)?;
                (doc.meshes, doc.morphs, doc.textures)
            } else {
                (hcs_io::load_meshes(path)?, Vec::new(), Vec::new())
            }
        }
        None => {
            let mut sphere = Mesh::uv_sphere(0.45, 48, 32);
            sphere.normalize_height(1.68);
            (vec![sphere], Vec::new(), Vec::new())
        }
    };

    let mut head_scale_hint = 1.0_f32;
    if let Some(bp_name) = cli.body_preset.as_deref() {
        if let Some(props) = hcs_core::BodyProportions::from_preset(bp_name) {
            head_scale_hint = props.head_scale;
            for m in &mut meshes {
                *m = hcs_core::sculpt_anime_body(m, &props);
            }
        }
    }

    if let Some(fp_name) = cli.face_preset.as_deref() {
        if let Some(props) = hcs_core::FaceProportions::from_preset(fp_name) {
            for m in &mut meshes {
                *m = hcs_core::sculpt_anime_face(m, &props);
            }
        }
    }

    let target_h = cli.normalize_height.or_else(|| {
        cli.preset
            .as_deref()
            .and_then(hcs_core::Archetype::from_preset_name)
            .map(|a| a.canonical_height_m())
    });
    if let Some(h) = target_h {
        for m in &mut meshes {
            m.normalize_height(h);
        }
    }

    // Tailor body-fitted 0.00mm-clipping outfit BEFORE head grafting so full-body height fractions stay exact
    if let Some(outfit_name) = cli.outfit_preset.as_deref() {
        if !meshes.is_empty() {
            let (culled_body, mut outfit_pieces) =
                hcs_core::tailor_outfit_for_body(&meshes[0], outfit_name);
            meshes[0] = culled_body;
            meshes.append(&mut outfit_pieces);
        }
    }

    // Graft real textured Genshin head + 3D hair + jewel eyes + Shape Keys onto the sculpted body neck
    if let Some(head_path) = &cli.graft_head {
        if !meshes.is_empty() {
            let head_doc = hcs_io::read_vlad(head_path)?;
            let (headless_body, mut grafted_heads, mut grafted_morphs) =
                hcs_core::graft_head_onto_body(
                    &meshes[0],
                    &head_doc.meshes,
                    &head_doc.morphs,
                    head_scale_hint,
                );
            meshes[0] = headless_body;
            meshes.append(&mut grafted_heads);
            morphs.append(&mut grafted_morphs);
            textures.extend(head_doc.textures);
        }
    }

    Ok((meshes, morphs, textures))
}

fn match_albedo_texture<'a>(
    mesh_name: &str,
    textures: &'a [hcs_io::VladTexture],
) -> Option<&'a hcs_io::VladTexture> {
    let mlow = mesh_name.to_ascii_lowercase();
    let albedos: Vec<&hcs_io::VladTexture> = textures
        .iter()
        .filter(|t| t.role == "albedo")
        .collect();
    if albedos.is_empty() {
        return None;
    }

    // Important: Sclera (`白目` / `眼白`) uses the `face_*` texture atlas, NOT `hair_iris_*`!
    let is_sclera = mesh_name.contains("白目") || mesh_name.contains("眼白") || mlow.contains("sclera");
    let keywords: &[&str] = if is_sclera
        || mlow.contains("head")
        || mlow.contains("face")
        || mesh_name.contains('面')
        || mesh_name.contains('脸')
        || mesh_name.contains('颜')
        || mesh_name.contains('顔')
        || mesh_name.contains('眉')
        || mesh_name.contains('睫')
        || mesh_name.contains('口')
        || mesh_name.contains('舌')
        || mesh_name.contains('齿')
        || mesh_name.contains("二重")
    {
        &["face", "head"]
    } else if mlow.contains("iris")
        || mlow.contains("eye")
        || mesh_name.contains('目')
        || mesh_name.contains('瞳')
        || mesh_name.contains('眼')
    {
        &["iris", "eye", "hair_iris"]
    } else if mlow.contains("front") || mlow.contains("sidelock") || mlow.contains("earcurtain") {
        &["front_cards", "bangs", "hair"]
    } else if mlow.contains("back") || mlow.contains("crown") {
        &["back_curtain", "hair"]
    } else if mlow.contains("bang") {
        &["bangs", "hair"]
    } else if mlow.contains("hair")
        || mlow.contains("ponytail")
        || mesh_name.contains('发')
        || mesh_name.contains('髪')
        || mesh_name.contains("头巾")
        || mesh_name.contains("头饰")
    {
        &["hair"]
    } else if mlow.contains("body")
        || mlow.contains("skin")
        || mesh_name.contains('体')
        || mesh_name.contains('肌')
    {
        &["body", "skin"]
    } else {
        &[]
    };

    for kw in keywords {
        if let Some(found) = albedos
            .iter()
            .find(|t| t.name.to_ascii_lowercase().contains(kw))
        {
            return Some(*found);
        }
    }
    None
}

struct GpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    renderer: NprRenderer,
    meshes: Vec<GpuMesh>,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

struct StudioApp {
    initial_meshes: Vec<Mesh>,
    morphs: Vec<hcs_core::MorphTarget>,
    initial_textures: Vec<hcs_io::VladTexture>,
    face_sdf_pgm: Option<PathBuf>,
    camera: OrbitCamera,
    settings: NprSettings,
    dragging: bool,
    last_cursor: Option<(f64, f64)>,
    gpu: Option<GpuState>,
}

impl StudioApp {
    fn new(
        initial_meshes: Vec<Mesh>,
        morphs: Vec<hcs_core::MorphTarget>,
        initial_textures: Vec<hcs_io::VladTexture>,
        face_sdf_pgm: Option<PathBuf>,
    ) -> Self {
        let mut camera = OrbitCamera::default();
        if let Some(first) = initial_meshes.first() {
            let (min, max) = first.bounds();
            let center = (min + max) * 0.5;
            let height = (max.y - min.y).max(0.2);
            camera.target = center;
            camera.distance = (height * 1.8).clamp(0.8, 12.0);
        }
        Self {
            initial_meshes,
            morphs,
            initial_textures,
            face_sdf_pgm,
            camera,
            settings: NprSettings::default(),
            dragging: false,
            last_cursor: None,
            gpu: None,
        }
    }

    fn init_gpu(&mut self, window: Arc<Window>) -> Result<()> {
        let size = window.inner_size();
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone())?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| anyhow::anyhow!("No compatible GPU adapter found"))?;

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("hcs_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: Default::default(),
            },
            None,
        ))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        // Prefer explicit --face-sdf PGM, else embedded .vlad `face_sdf` TXTR chunk
        let face_sdf_rgba = self
            .face_sdf_pgm
            .as_deref()
            .and_then(hcs_npr::load_pgm16_as_rgba8)
            .or_else(|| {
                self.initial_textures
                    .iter()
                    .find(|t| t.role == "face_sdf")
                    .and_then(|t| hcs_npr::decode_png_rgba8(&t.data))
            });

        let renderer = NprRenderer::new(
            &device,
            &queue,
            format,
            config.width,
            config.height,
            face_sdf_rgba,
        );
        let meshes = self
            .initial_meshes
            .iter()
            .map(|m| {
                let albedo_bg = match_albedo_texture(&m.name, &self.initial_textures)
                    .and_then(|t| hcs_npr::decode_png_rgba8(&t.data).map(|img| (t, img)))
                    .map(|(t, (w, h, rgba))| {
                        renderer.create_albedo_bind_group(&device, &queue, &t.name, w, h, &rgba)
                    });
                GpuMesh::from_mesh(&device, m, albedo_bg)
            })
            .collect();

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

        self.gpu = Some(GpuState {
            window,
            surface,
            device,
            queue,
            config,
            renderer,
            meshes,
            egui_ctx,
            egui_state,
            egui_renderer,
        });
        Ok(())
    }

    fn render_frame(&mut self) {
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        let aspect = gpu.config.width as f32 / gpu.config.height.max(1) as f32;
        let cam_uniform = CameraUniform::new(self.camera.view_proj(aspect), self.camera.eye());
        gpu.renderer
            .update_uniforms(&gpu.queue, &cam_uniform, &self.settings);

        let frame = match gpu.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                gpu.surface.configure(&gpu.device, &gpu.config);
                return;
            }
            Err(e) => {
                log::error!("Surface error: {e}");
                return;
            }
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let raw_input = gpu.egui_state.take_egui_input(&gpu.window);
        let settings = &mut self.settings;
        let morphs = &mut self.morphs;
        let mesh_count = gpu.meshes.len();
        let mut morphs_dirty = false;
        let mut fix_hair_normals = false;
        let full_output = gpu.egui_ctx.run(raw_input, |ctx| {
            egui::SidePanel::left("npr_panel")
                .default_width(270.0)
                .show(ctx, |ui| {
                    ui.heading("HoYo Character Studio");
                    ui.label(format!("Meshes: {mesh_count} | Shape Keys: {}", morphs.len()));
                    ui.separator();

                    ui.label("Shader Mode");
                    for mode in [
                        ShaderMode::Auto,
                        ShaderMode::RampCel,
                        ShaderMode::FaceSdf,
                        ShaderMode::HairAngelRing,
                        ShaderMode::EyeParallax,
                        ShaderMode::StockingFresnel,
                        ShaderMode::MatcapMetal,
                        ShaderMode::GemVision,
                    ] {
                        ui.selectable_value(&mut settings.mode, mode, mode.label());
                    }

                    ui.separator();
                    ui.label("Sun / Key Light");
                    ui.add(
                        egui::Slider::new(&mut settings.light_azimuth_deg, -180.0..=180.0)
                            .text("Azimuth"),
                    );
                    ui.add(
                        egui::Slider::new(&mut settings.light_elevation_deg, -60.0..=85.0)
                            .text("Elevation"),
                    );

                    ui.separator();
                    ui.label("Cel Ramp & Rim");
                    ui.add(
                        egui::Slider::new(&mut settings.shadow_threshold, 0.05..=0.95)
                            .text("Threshold"),
                    );
                    ui.add(
                        egui::Slider::new(&mut settings.shadow_softness, 0.002..=0.25)
                            .text("Softness"),
                    );
                    ui.add(
                        egui::Slider::new(&mut settings.rim_power, 1.0..=10.0).text("Rim Power"),
                    );

                    ui.separator();
                    ui.checkbox(&mut settings.outline_enabled, "Inverted Hull Outline");
                    ui.checkbox(&mut settings.through_hair_eyes, "Through-Hair Eyes (Genshin)");
                    ui.add(
                        egui::Slider::new(&mut settings.outline_width, 0.0..=0.015)
                            .text("Outline Width"),
                    );
                    ui.add(
                        egui::Slider::new(&mut settings.outline_sketchiness, 0.0..=0.6)
                            .text("Sketchy 2D Ink"),
                    );

                    if settings.mode == ShaderMode::HairAngelRing || settings.mode == ShaderMode::Auto {
                        ui.separator();
                        ui.label("Hair Angel Ring");
                        ui.add(
                            egui::Slider::new(&mut settings.angel_ring_intensity, 0.0..=2.0)
                                .text("Intensity"),
                        );
                        ui.add(
                            egui::Slider::new(&mut settings.angel_ring_offset, -0.5..=0.8)
                                .text("Offset"),
                        );
                        ui.add(
                            egui::Slider::new(&mut settings.angel_ring_width, 0.02..=0.4)
                                .text("Width"),
                        );
                        if ui.button("Fix Hair Normals (1-Click Spherical)").clicked() {
                            fix_hair_normals = true;
                        }
                    }

                    ui.separator();
                    ui.label("Palette");
                    ui.horizontal(|ui| {
                        ui.label("Base");
                        ui.color_edit_button_rgba_unmultiplied(&mut settings.base_color);
                        ui.label("Shadow");
                        ui.color_edit_button_rgba_unmultiplied(&mut settings.shadow_color);
                    });
                    ui.horizontal(|ui| {
                        ui.label("SSS");
                        ui.color_edit_button_rgba_unmultiplied(&mut settings.sss_color);
                        ui.label("Outline");
                        ui.color_edit_button_rgba_unmultiplied(&mut settings.outline_color);
                    });

                    if !morphs.is_empty() {
                        ui.separator();
                        egui::CollapsingHeader::new(format!("Shape Keys ({})", morphs.len()))
                            .default_open(true)
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    if ui.button("Neutral").clicked() {
                                        for m in morphs.iter_mut() {
                                            m.weight = 0.0;
                                        }
                                        morphs_dirty = true;
                                    }
                                    if ui.button("Happy").clicked() {
                                        for m in morphs.iter_mut() {
                                            let n = m.name.as_str();
                                            m.weight = if n.contains("笑い") || n.to_ascii_lowercase().contains("smile") {
                                                1.0
                                            } else {
                                                0.0
                                            };
                                        }
                                        morphs_dirty = true;
                                    }
                                    if ui.button("Wink").clicked() {
                                        for m in morphs.iter_mut() {
                                            let n = m.name.as_str();
                                            m.weight = if n == "ウィンク" || n.to_ascii_lowercase().contains("wink") {
                                                1.0
                                            } else {
                                                0.0
                                            };
                                        }
                                        morphs_dirty = true;
                                    }
                                    if ui.button("Surprised").clicked() {
                                        for m in morphs.iter_mut() {
                                            let n = m.name.as_str();
                                            m.weight = if n.contains("びっくり") || n.contains("あ") || n.to_ascii_lowercase().contains("surprise") {
                                                0.85
                                            } else {
                                                0.0
                                            };
                                        }
                                        morphs_dirty = true;
                                    }
                                });
                                egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                                    for m in morphs.iter_mut() {
                                        if ui
                                            .add(
                                                egui::Slider::new(&mut m.weight, 0.0..=1.0)
                                                    .text(&m.name),
                                            )
                                            .changed()
                                        {
                                            morphs_dirty = true;
                                        }
                                    }
                                });
                            });
                    }
                });
        });

        if fix_hair_normals {
            for (rest, gpu_mesh) in self.initial_meshes.iter_mut().zip(gpu.meshes.iter()) {
                let low = rest.name.to_ascii_lowercase();
                if low.contains("hair") || low.contains("bang") || low.contains("ponytail") {
                    let (min, max) = rest.bounds();
                    let center = (min + max) * 0.5;
                    rest.apply_spherical_normal_transfer(center, 0.85);
                    rest.compute_smooth_normals();
                    gpu.queue.write_buffer(
                        &gpu_mesh.vertex_buffer,
                        0,
                        bytemuck::cast_slice(&rest.vertices),
                    );
                }
            }
        }

        if morphs_dirty {
            for (rest, gpu_mesh) in self.initial_meshes.iter().zip(gpu.meshes.iter()) {
                let deformed = hcs_core::evaluate_morphs(rest, &self.morphs);
                gpu.queue.write_buffer(
                    &gpu_mesh.vertex_buffer,
                    0,
                    bytemuck::cast_slice(&deformed.vertices),
                );
            }
        }

        gpu.egui_state
            .handle_platform_output(&gpu.window, full_output.platform_output);
        let tris = gpu
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);

        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [gpu.config.width, gpu.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        for (id, delta) in &full_output.textures_delta.set {
            gpu.egui_renderer
                .update_texture(&gpu.device, &gpu.queue, *id, delta);
        }

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("studio_encoder"),
            });

        gpu.renderer
            .render(&mut encoder, &view, &gpu.meshes, &self.settings);

        gpu.egui_renderer
            .update_buffers(&gpu.device, &gpu.queue, &mut encoder, &tris, &screen_desc);

        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut pass = pass.forget_lifetime();
            gpu.egui_renderer.render(&mut pass, &tris, &screen_desc);
        }

        for id in &full_output.textures_delta.free {
            gpu.egui_renderer.free_texture(id);
        }

        gpu.queue.submit(std::iter::once(encoder.finish()));
        frame.present();
    }
}

impl ApplicationHandler for StudioApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("HoYo Character Studio — NPR Viewport")
            .with_inner_size(PhysicalSize::new(1280, 800));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        if let Err(e) = self.init_gpu(window) {
            log::error!("Failed to initialize GPU: {e}");
            event_loop.exit();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let egui_consumed = if let Some(gpu) = self.gpu.as_mut() {
            gpu.egui_state.on_window_event(&gpu.window, &event).consumed
        } else {
            false
        };

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    if new_size.width > 0 && new_size.height > 0 {
                        gpu.config.width = new_size.width;
                        gpu.config.height = new_size.height;
                        gpu.surface.configure(&gpu.device, &gpu.config);
                        gpu.renderer
                            .resize(&gpu.device, new_size.width, new_size.height);
                    }
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } if !egui_consumed => {
                self.dragging = state == ElementState::Pressed;
                if !self.dragging {
                    self.last_cursor = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } if self.dragging && !egui_consumed => {
                if let Some((lx, ly)) = self.last_cursor {
                    self.camera
                        .orbit((position.x - lx) as f32, (position.y - ly) as f32);
                }
                self.last_cursor = Some((position.x, position.y));
            }
            WindowEvent::MouseWheel { delta, .. } if !egui_consumed => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y / 40.0) as f32,
                };
                self.camera.zoom(scroll);
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
                if let Some(gpu) = &self.gpu {
                    gpu.window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() -> Result<()> {
    env_logger::init();
    let cli = Cli::parse();
    let (meshes, morphs, textures) = load_initial_scene(&cli)?;

    if let Some(out_path) = &cli.export_vlad {
        let name = out_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("character")
            .to_string();
        let manifest = hcs_core::CharacterManifest {
            schema_version: "1.0.0".into(),
            name,
            archetype: hcs_core::Archetype::MediumFemale,
            scale_meters: cli.normalize_height.unwrap_or(1.68),
            slots: hcs_core::CharacterSlots::default(),
            mesh_textures: Default::default(),
            npr: hcs_core::NprManifestConfig::default(),
        };
        let doc = hcs_io::VladDocument {
            manifest: Some(manifest),
            meshes,
            morphs,
            textures,
        };
        hcs_io::write_vlad(out_path, &doc)?;
        println!(
            "Exported {} mesh(es), {} shape key(s), {} texture(s) to {}",
            doc.meshes.len(),
            doc.morphs.len(),
            doc.textures.len(),
            out_path.display()
        );
        return Ok(());
    }

    if cli.inspect {
        println!(
            "hoyo-char-studio (inspect mode) — {} mesh(es), {} shape key(s), {} texture(s)",
            meshes.len(),
            morphs.len(),
            textures.len()
        );
        for m in &meshes {
            let (min, max) = m.bounds();
            let size: Vec3 = max - min;
            let shader = ShaderMode::Auto.resolve_for_mesh(&m.name).label();
            let tex_label = match_albedo_texture(&m.name, &textures)
                .map(|t| t.name.as_str())
                .unwrap_or("<white fallback>");
            println!(
                "  - {}: {} verts, {} tris, size=({:.3}, {:.3}, {:.3}) m | shader={} | albedo={}",
                m.name,
                m.vertices.len(),
                m.indices.len() / 3,
                size.x,
                size.y,
                size.z,
                shader,
                tex_label
            );
        }
        if !morphs.is_empty() {
            let preview: Vec<&str> = morphs.iter().take(8).map(|m| m.name.as_str()).collect();
            println!(
                "  - [Shape Keys] {} total (sample: {}{})",
                morphs.len(),
                preview.join(", "),
                if morphs.len() > 8 { ", ..." } else { "" }
            );
        }
        if let Some(sdf) = textures.iter().find(|t| t.role == "face_sdf") {
            println!("  - [Face SDF] {} ({}x{})", sdf.name, sdf.width, sdf.height);
        }
        return Ok(());
    }

    if cli.qa_clip {
        let skin = meshes
            .iter()
            .find(|m| {
                let l = m.name.to_ascii_lowercase();
                l.contains("body") || l.contains("skin")
            })
            .or_else(|| meshes.first());

        let Some(skin_mesh) = skin else {
            println!("qa-clip [SKIP] no meshes loaded");
            return Ok(());
        };

        let others: Vec<&Mesh> = meshes
            .iter()
            .filter(|m| m.name != skin_mesh.name)
            .collect();

        if others.is_empty() {
            println!(
                "qa-clip [SKIP] only 1 mesh ('{}') — need at least skin + 1 cloth/hair mesh",
                skin_mesh.name
            );
            return Ok(());
        }

        let proximity_m = (cli.qa_margin_mm / 1000.0).max(0.001);
        println!(
            "qa-clip — skin='{}' ({} verts) vs {} layer(s), margin={:.1} mm",
            skin_mesh.name,
            skin_mesh.vertices.len(),
            others.len(),
            cli.qa_margin_mm
        );
        for other in others {
            let report = hcs_qa::detect_skin_cloth_clipping(skin_mesh, other, proximity_m);
            let status = if report.clipping_vertices == 0 {
                "PASS"
            } else {
                "FAIL"
            };
            println!(
                "  [{status}] {} -> {} clipping verts | max_pen={:.2} mm | suggested_pushout={:.2} mm",
                report.cloth_mesh,
                report.clipping_vertices,
                report.max_penetration_mm,
                report.suggested_pushout_mm
            );
            for hit in report.sample_hits.iter().take(3) {
                println!(
                    "     • v{} ({}) pos=({:.3}, {:.3}, {:.3}) pen={:.2} mm",
                    hit.skin_vertex_index,
                    hit.body_zone,
                    hit.position[0],
                    hit.position[1],
                    hit.position[2],
                    hit.penetration_mm
                );
            }
        }
        return Ok(());
    }

    if cli.qa_stress_poses {
        let skin_mesh = meshes
            .iter()
            .find(|m| {
                let l = m.name.to_ascii_lowercase();
                l.contains("body") || l.contains("skin") || l.contains("体") || l.contains("肌")
            })
            .unwrap_or(&meshes[0]);
        let others: Vec<&Mesh> = meshes
            .iter()
            .filter(|m| m.name != skin_mesh.name)
            .collect();
        let (min, max) = skin_mesh.bounds();
        let height = (max.y - min.y).max(0.5);
        let proximity_m = (cli.qa_margin_mm / 1000.0).max(0.001);
        let report = hcs_qa::run_stress_pose_qa(skin_mesh, &others, height, proximity_m);
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    if cli.qa_focal_budget {
        let report = hcs_qa::analyze_focal_poly_budget(&meshes);
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    if let Some(cull_out) = &cli.qa_cull_skin {
        let skin_idx = meshes
            .iter()
            .position(|m| {
                let l = m.name.to_ascii_lowercase();
                l.contains("body") || l.contains("skin") || l.contains("体") || l.contains("肌")
            })
            .unwrap_or(0);
        let clothes: Vec<&Mesh> = meshes
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != skin_idx)
            .map(|(_, m)| m)
            .collect();
        let (culled_skin, report) =
            hcs_qa::cull_hidden_skin_triangles(&meshes[skin_idx], &clothes, 0.04);
        let mut out_meshes = meshes.clone();
        out_meshes[skin_idx] = culled_skin;
        let doc = hcs_io::VladDocument {
            manifest: None,
            meshes: out_meshes,
            morphs,
            textures,
        };
        hcs_io::write_vlad(cull_out, &doc)?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    if let Some(glb_path) = &cli.export_glb {
        hcs_io::write_glb(glb_path, &meshes)?;
        println!(
            "Exported {} mesh(es) to GLB: {}",
            meshes.len(),
            glb_path.display()
        );
        return Ok(());
    }

    if let Some(vrm_path) = &cli.export_vrm {
        let name = vrm_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Genshin_Avatar");
        hcs_io::write_vrm1(vrm_path, name, &meshes)?;
        println!(
            "Exported {} mesh(es) to VRM 1.0: {}",
            meshes.len(),
            vrm_path.display()
        );
        return Ok(());
    }

    if let Some(fix_out) = &cli.qa_fix_clip {
        let mut fixed_meshes = meshes.clone();
        let skin_idx = fixed_meshes
            .iter()
            .position(|m| {
                let l = m.name.to_ascii_lowercase();
                l.contains("body") || l.contains("skin")
            })
            .unwrap_or(0);
        let skin_clone = fixed_meshes[skin_idx].clone();
        let proximity_m = (cli.qa_margin_mm / 1000.0).max(0.001);
        let mut repaired_layers = 0usize;

        for (i, other) in fixed_meshes.iter_mut().enumerate() {
            if i == skin_idx {
                continue;
            }
            let report = hcs_qa::detect_skin_cloth_clipping(&skin_clone, other, proximity_m);
            if report.clipping_vertices > 0 {
                hcs_qa::pushout_cloth(other, report.suggested_pushout_mm / 1000.0);
                repaired_layers += 1;
                println!(
                    "qa-fix-clip: pushed '{}' outward by {:.2} mm (was {} clips)",
                    other.name, report.suggested_pushout_mm, report.clipping_vertices
                );
            }
        }
        let doc = hcs_io::VladDocument {
            manifest: None,
            meshes: fixed_meshes,
            morphs,
            textures,
        };
        hcs_io::write_vlad(fix_out, &doc)?;
        println!(
            "qa-fix-clip [OK] repaired {repaired_layers} layer(s) -> {}",
            fix_out.display()
        );
        return Ok(());
    }

    if let Some(out_dir) = &cli.render_turntable {
        std::fs::create_dir_all(out_dir)?;
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .or_else(|| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            }))
        })
        .ok_or_else(|| anyhow::anyhow!("No GPU or software adapter available for headless render"))?;

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("hcs_headless_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: Default::default(),
            },
            None,
        ))?;

        let color_format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let face_sdf_rgba = cli
            .face_sdf
            .as_deref()
            .and_then(hcs_npr::load_pgm16_as_rgba8)
            .or_else(|| {
                textures
                    .iter()
                    .find(|t| t.role == "face_sdf")
                    .and_then(|t| hcs_npr::decode_png_rgba8(&t.data))
            });

        let ss_w = cli.width.max(1) * 2;
        let ss_h = cli.height.max(1) * 2;
        let renderer = NprRenderer::new(
            &device,
            &queue,
            color_format,
            ss_w,
            ss_h,
            face_sdf_rgba,
        );

        let gpu_meshes: Vec<GpuMesh> = meshes
            .iter()
            .map(|m| {
                let albedo_bg = match_albedo_texture(&m.name, &textures)
                    .and_then(|t| hcs_npr::decode_png_rgba8(&t.data).map(|img| (t, img)))
                    .map(|(t, (w, h, rgba))| {
                        renderer.create_albedo_bind_group(&device, &queue, &t.name, w, h, &rgba)
                    });
                GpuMesh::from_mesh(&device, m, albedo_bg)
            })
            .collect();

        // Compute combined bounding box across all meshes for auto-framing
        let mut min_all = Vec3::splat(f32::INFINITY);
        let mut max_all = Vec3::splat(f32::NEG_INFINITY);
        for m in &meshes {
            let (mn, mx) = m.bounds();
            min_all = min_all.min(mn);
            max_all = max_all.max(mx);
        }
        let center = (min_all + max_all) * 0.5;
        let height = (max_all.y - min_all.y).max(0.3);

        let mut cam = OrbitCamera::default();
        if cli.camera_mode.eq_ignore_ascii_case("portrait") {
            let face_y = max_all.y - (height * 0.115).clamp(0.08, 0.22);
            cam.target = Vec3::new(0.0, face_y, -0.025);
            cam.distance = (height * 0.36).clamp(0.42, 0.95);
            cam.pitch = 0.04;
        } else {
            cam.target = center;
            cam.distance = (height * 1.9).clamp(0.8, 12.0);
            cam.pitch = 0.08;
        }

        let settings = NprSettings::default();
        let aspect = cli.width as f32 / cli.height.max(1) as f32;
        let n_angles = cli.angles.max(1);

        for i in 0..n_angles {
            let deg = (i as f32 / n_angles as f32) * 360.0;
            cam.yaw = deg.to_radians();
            let cam_u = CameraUniform::new(cam.view_proj(aspect), cam.eye());
            renderer.update_uniforms(&queue, &cam_u, &settings);
            let out_png = out_dir.join(format!("turntable_{i:02}_{:03}deg.png", deg.round() as u32));
            renderer
                .render_offscreen_png(
                    &device,
                    &queue,
                    ss_w,
                    ss_h,
                    color_format,
                    &gpu_meshes,
                    &settings,
                    &out_png,
                )
                .map_err(|e| anyhow::anyhow!(e))?;
            hcs_npr::downsample_png_lanczos(&out_png, cli.width.max(1), cli.height.max(1))
                .map_err(|e| anyhow::anyhow!(e))?;
            println!("Rendered (2x SSAA) {}", out_png.display());
        }
        return Ok(());
    }

    let event_loop = EventLoop::new()?;
    let mut app = StudioApp::new(meshes, morphs, textures, cli.face_sdf);
    event_loop.run_app(&mut app)?;
    Ok(())
}
