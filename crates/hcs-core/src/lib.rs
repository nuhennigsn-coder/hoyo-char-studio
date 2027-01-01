pub mod body;
pub mod face;
pub mod hair;
pub mod manifest;
pub mod mesh;
pub mod modeling;
pub mod morph;
pub mod npr;
pub mod rig;

pub use body::{sculpt_anime_body, BodyProportions};
pub use face::{sculpt_anime_face, FaceProportions};
pub use hair::{BraidSpec, HairStrandSpec};
pub use manifest::{Archetype, CharacterManifest, CharacterSlots, NprManifestConfig, SlotConfig};
pub use mesh::{Mesh, Vertex};
pub use modeling::{
    apply_fabric_pleats, bake_skin_sss_blush, bake_vertical_ao, compute_twist_weights,
    extract_cloth_shell, generate_anime_eye_pair, mirror_x,
};
pub use morph::{evaluate_morphs, Lattice5x5x5, MorphDelta, MorphTarget};
pub use npr::{NprSettings, ShaderMode};
pub use rig::{auto_skin_mesh, BoneDef, Skeleton, SkinWeights};
