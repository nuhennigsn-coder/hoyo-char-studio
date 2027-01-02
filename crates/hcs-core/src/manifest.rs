use serde::{Deserialize, Serialize};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ManifestError {
    #[error("failed to read manifest: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to parse manifest JSON: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Archetype {
    TallFemale,
    MediumFemale,
    ShortFemale,
    TallMale,
    MediumMale,
    Custom,
}

impl Archetype {
    /// Canonical Genshin Impact real-scale target height in meters.
    pub fn canonical_height_m(&self) -> f32 {
        match self {
            Archetype::TallFemale => 1.68,
            Archetype::MediumFemale => 1.58,
            Archetype::ShortFemale => 1.35,
            Archetype::TallMale => 1.80,
            Archetype::MediumMale => 1.66,
            Archetype::Custom => 1.68,
        }
    }

    pub fn from_preset_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "tall_female" => Some(Archetype::TallFemale),
            "medium_female" => Some(Archetype::MediumFemale),
            "short_female" => Some(Archetype::ShortFemale),
            "tall_male" => Some(Archetype::TallMale),
            "medium_male" => Some(Archetype::MediumMale),
            "custom" => Some(Archetype::Custom),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SlotConfig {
    pub mesh: String,
    pub material_id: Option<String>,
    pub fabric_dna_bundle: Option<String>,
    pub culling_mask: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CharacterSlots {
    pub face: Option<SlotConfig>,
    pub body: Option<SlotConfig>,
    pub hair: Option<SlotConfig>,
    #[serde(default)]
    pub outfit: Vec<SlotConfig>,
    #[serde(default)]
    pub accessories: Vec<SlotConfig>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NprManifestConfig {
    pub face_sdf_map: Option<String>,
    pub shadow_ramp_map: Option<String>,
    #[serde(default = "default_outline_width")]
    pub outline_width: f32,
    #[serde(default = "default_outline_color")]
    pub outline_color: [f32; 4],
    #[serde(default = "default_angel_ring_intensity")]
    pub angel_ring_intensity: f32,
    #[serde(default = "default_true")]
    pub through_hair_stencil: bool,
}

fn default_outline_width() -> f32 {
    0.002
}
fn default_outline_color() -> [f32; 4] {
    [0.14, 0.09, 0.11, 1.0]
}
fn default_angel_ring_intensity() -> f32 {
    0.65
}
fn default_true() -> bool {
    true
}

impl Default for NprManifestConfig {
    fn default() -> Self {
        Self {
            face_sdf_map: None,
            shadow_ramp_map: None,
            outline_width: default_outline_width(),
            outline_color: default_outline_color(),
            angel_ring_intensity: default_angel_ring_intensity(),
            through_hair_stencil: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CharacterManifest {
    pub schema_version: String,
    pub name: String,
    pub archetype: Archetype,
    pub scale_meters: f32,
    pub slots: CharacterSlots,
    #[serde(default)]
    pub mesh_textures: std::collections::HashMap<String, String>,
    #[serde(default)]
    pub npr: NprManifestConfig,
}

impl CharacterManifest {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ManifestError> {
        let raw = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), ManifestError> {
        let raw = serde_json::to_string_pretty(self)?;
        std::fs::write(path, raw)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_roundtrip_json() {
        let m = CharacterManifest {
            schema_version: "0.1.0".into(),
            name: "Lumine_Prototype".into(),
            archetype: Archetype::MediumFemale,
            scale_meters: 1.62,
            slots: CharacterSlots::default(),
            mesh_textures: Default::default(),
            npr: NprManifestConfig::default(),
        };
        let json = serde_json::to_string(&m).unwrap();
        let parsed: CharacterManifest = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.name, "Lumine_Prototype");
        assert_eq!(parsed.archetype, Archetype::MediumFemale);
    }
}
