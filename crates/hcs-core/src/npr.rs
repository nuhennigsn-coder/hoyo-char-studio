use glam::Vec3;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ShaderMode {
    Auto,
    RampCel,
    FaceSdf,
    HairAngelRing,
    EyeParallax,
    StockingFresnel,
    MatcapMetal,
    GemVision,
}

impl ShaderMode {
    pub fn label(self) -> &'static str {
        match self {
            ShaderMode::Auto => "Auto (Per-Part Genshin)",
            ShaderMode::RampCel => "Ramp Cel (Body/Cloth)",
            ShaderMode::FaceSdf => "Face SDF (Head)",
            ShaderMode::HairAngelRing => "Hair Angel Ring",
            ShaderMode::EyeParallax => "Eye Parallax (Jewel Iris)",
            ShaderMode::StockingFresnel => "Stocking Fresnel",
            ShaderMode::MatcapMetal => "MatCap Metal (Gold/Armor)",
            ShaderMode::GemVision => "Gem / Vision (Fresnel Crystal)",
        }
    }

    /// Classifies a mesh/material name (English or official HoYoverse CJK PMX/Studio naming)
    /// into the appropriate Genshin NPR shader when in `Auto` mode.
    pub fn resolve_for_mesh(self, mesh_name: &str) -> Self {
        if self != ShaderMode::Auto {
            return self;
        }
        let lower = mesh_name.to_ascii_lowercase();
        let is_sclera =
            mesh_name.contains("白目") || mesh_name.contains("眼白") || lower.contains("sclera");
        if !is_sclera
            && (lower.contains("eye")
                || lower.contains("iris")
                || lower.contains("lash")
                || lower.contains("brow")
                || mesh_name.contains('目')
                || mesh_name.contains('瞳')
                || mesh_name.contains('眼')
                || mesh_name.contains('睫')
                || mesh_name.contains('眉')
                || mesh_name.contains("二重"))
        {
            ShaderMode::EyeParallax
        } else if lower.contains("gem")
            || lower.contains("vision")
            || lower.contains("crystal")
            || lower.contains("jewel")
            || mesh_name.contains('宝')
            || mesh_name.contains('晶')
        {
            ShaderMode::GemVision
        } else if lower.contains("metal")
            || lower.contains("gold")
            || lower.contains("armor")
            || lower.contains("buckle")
            || lower.contains("brooch")
            || mesh_name.contains('金')
            || mesh_name.contains("发饰")
            || mesh_name.contains('铁')
        {
            ShaderMode::MatcapMetal
        } else if lower.contains("stocking")
            || lower.contains("tight")
            || lower.contains("sock")
            || mesh_name.contains('足')
            || mesh_name.contains('袜')
            || mesh_name.contains('丝')
        {
            ShaderMode::StockingFresnel
        } else if is_sclera
            || lower.contains("face")
            || lower.contains("head")
            || mesh_name.contains('颜')
            || mesh_name.contains('顔')
            || mesh_name.contains('脸')
            || mesh_name.contains('面')
        {
            ShaderMode::FaceSdf
        } else if lower.contains("hair")
            || lower.contains("bang")
            || lower.contains("ponytail")
            || lower.contains("sidelock")
            || lower.contains("curtain")
            || mesh_name.contains('髪')
            || (mesh_name.contains('发') && !mesh_name.contains("发饰"))
        {
            ShaderMode::HairAngelRing
        } else {
            ShaderMode::RampCel
        }
    }
}

/// Live NPR lookdev parameters shared between UI controls and GPU uniform buffers.
#[derive(Clone, Debug)]
pub struct NprSettings {
    pub mode: ShaderMode,
    pub light_azimuth_deg: f32,
    pub light_elevation_deg: f32,
    pub base_color: [f32; 4],
    pub shadow_color: [f32; 4],
    pub sss_color: [f32; 4],
    pub rim_color: [f32; 4],
    pub rim_power: f32,
    pub shadow_threshold: f32,
    pub shadow_softness: f32,
    pub outline_enabled: bool,
    pub outline_width: f32,
    pub outline_color: [f32; 4],
    pub angel_ring_intensity: f32,
    pub angel_ring_offset: f32,
    pub angel_ring_width: f32,
    pub outline_sketchiness: f32,
    pub through_hair_eyes: bool,
}

impl Default for NprSettings {
    fn default() -> Self {
        Self {
            mode: ShaderMode::Auto,
            light_azimuth_deg: 35.0,
            light_elevation_deg: 25.0,
            base_color: [1.0, 1.0, 1.0, 1.0],
            shadow_color: [0.76, 0.62, 0.68, 1.0],
            sss_color: [0.95, 0.48, 0.42, 1.0],
            rim_color: [1.0, 0.96, 0.90, 1.0],
            rim_power: 4.0,
            shadow_threshold: 0.48,
            shadow_softness: 0.04,
            outline_enabled: true,
            outline_width: 0.0035,
            outline_color: [0.16, 0.10, 0.13, 1.0],
            angel_ring_intensity: 0.70,
            angel_ring_offset: 0.18,
            angel_ring_width: 0.12,
            outline_sketchiness: 0.15,
            through_hair_eyes: true,
        }
    }
}

impl NprSettings {
    pub fn light_dir(&self) -> Vec3 {
        let az = self.light_azimuth_deg.to_radians();
        let el = self.light_elevation_deg.to_radians();
        Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).normalize()
    }
}
