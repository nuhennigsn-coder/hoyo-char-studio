pub mod hair;
pub mod manifest;
pub mod mesh;
pub mod modeling;
pub mod morph;
pub mod npr;

pub use hair::HairStrandSpec;
pub use manifest::{Archetype, CharacterManifest, CharacterSlots, NprManifestConfig, SlotConfig};
pub use mesh::{Mesh, Vertex};
pub use modeling::{bake_vertical_ao, extract_cloth_shell, mirror_x};
pub use morph::{evaluate_morphs, Lattice5x5x5, MorphDelta, MorphTarget};
pub use npr::{NprSettings, ShaderMode};
