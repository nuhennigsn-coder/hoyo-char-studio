use crate::Mesh;
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

/// A single bone in a canonical HoYoverse / VRM 1.0 humanoid skeleton.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoneDef {
    pub name: String,
    /// Optional VRM 1.0 `VRMC_vrm.humanoid.humanBones` key (e.g. `"hips"`, `"head"`).
    pub vrm_bone: Option<String>,
    pub parent: Option<usize>,
    pub head: [f32; 3],
    pub tail: [f32; 3],
}

/// Complete humanoid skeleton with parent hierarchy and inverse bind matrices.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Skeleton {
    pub height_m: f32,
    pub bones: Vec<BoneDef>,
}

/// Per-vertex GPU skinning data (up to 4 bone influences, weights normalized to 1.0).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct SkinWeights {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

impl Skeleton {
    /// Generates a 21-bone canonical Genshin / VRM 1.0 humanoid skeleton
    /// (17 required VRM humanoid bones + 4 limb twist bones) scaled to `height_m`.
    pub fn genshin_humanoid(height_m: f32) -> Self {
        let h = height_m.max(0.5);
        let b = |name: &str, vrm: Option<&str>, parent: Option<usize>, head: [f32; 3], tail: [f32; 3]| BoneDef {
            name: name.to_string(),
            vrm_bone: vrm.map(|s| s.to_string()),
            parent,
            head: [head[0] * h, head[1] * h, head[2] * h],
            tail: [tail[0] * h, tail[1] * h, tail[2] * h],
        };

        let bones = vec![
            // 0..4: Core torso & head
            b("Hips", Some("hips"), None, [0.0, 0.52, 0.0], [0.0, 0.60, 0.0]),
            b("Spine", Some("spine"), Some(0), [0.0, 0.60, 0.0], [0.0, 0.70, 0.0]),
            b("Chest", Some("chest"), Some(1), [0.0, 0.70, 0.0], [0.0, 0.82, 0.0]),
            b("Neck", Some("neck"), Some(2), [0.0, 0.82, 0.0], [0.0, 0.87, 0.0]),
            b("Head", Some("head"), Some(3), [0.0, 0.87, 0.0], [0.0, 1.00, 0.0]),
            // 5..7: Left arm (+X)
            b("LeftUpperArm", Some("leftUpperArm"), Some(2), [0.09, 0.80, 0.0], [0.22, 0.70, 0.0]),
            b("LeftLowerArm", Some("leftLowerArm"), Some(5), [0.22, 0.70, 0.0], [0.34, 0.58, 0.0]),
            b("LeftHand", Some("leftHand"), Some(6), [0.34, 0.58, 0.0], [0.40, 0.52, 0.0]),
            // 8..10: Right arm (-X)
            b("RightUpperArm", Some("rightUpperArm"), Some(2), [-0.09, 0.80, 0.0], [-0.22, 0.70, 0.0]),
            b("RightLowerArm", Some("rightLowerArm"), Some(8), [-0.22, 0.70, 0.0], [-0.34, 0.58, 0.0]),
            b("RightHand", Some("rightHand"), Some(9), [-0.34, 0.58, 0.0], [-0.40, 0.52, 0.0]),
            // 11..13: Left leg (+X)
            b("LeftUpperLeg", Some("leftUpperLeg"), Some(0), [0.055, 0.50, 0.0], [0.055, 0.27, 0.0]),
            b("LeftLowerLeg", Some("leftLowerLeg"), Some(11), [0.055, 0.27, 0.0], [0.055, 0.05, 0.0]),
            b("LeftFoot", Some("leftFoot"), Some(12), [0.055, 0.05, 0.0], [0.055, 0.00, 0.08]),
            // 14..16: Right leg (-X)
            b("RightUpperLeg", Some("rightUpperLeg"), Some(0), [-0.055, 0.50, 0.0], [-0.055, 0.27, 0.0]),
            b("RightLowerLeg", Some("rightLowerLeg"), Some(14), [-0.055, 0.27, 0.0], [-0.055, 0.05, 0.0]),
            b("RightFoot", Some("rightFoot"), Some(15), [-0.055, 0.05, 0.0], [-0.055, 0.00, 0.08]),
            // 17..20: 4 Limb Twist Bones (2AM / Genshin anti-candy-wrapper)
            b("LeftUpperArmTwist", None, Some(5), [0.155, 0.75, 0.0], [0.22, 0.70, 0.0]),
            b("LeftLowerArmTwist", None, Some(6), [0.28, 0.64, 0.0], [0.34, 0.58, 0.0]),
            b("RightUpperArmTwist", None, Some(8), [-0.155, 0.75, 0.0], [-0.22, 0.70, 0.0]),
            b("RightLowerArmTwist", None, Some(9), [-0.28, 0.64, 0.0], [-0.34, 0.58, 0.0]),
        ];

        Self { height_m: h, bones }
    }

    /// Computes column-major 4x4 inverse bind matrices for glTF / VRM 1.0 `skins[0].inverseBindMatrices`.
    pub fn inverse_bind_matrices(&self) -> Vec<[f32; 16]> {
        self.bones
            .iter()
            .map(|b| Mat4::from_translation(-Vec3::from_array(b.head)).to_cols_array())
            .collect()
    }
}

fn dist_sq_point_segment(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq < 1e-8 {
        return (p - a).length_squared();
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    (p - (a + ab * t)).length_squared()
}

/// Computes automatic smooth capsule-distance skinning weights (top-4 bones, normalized)
/// for any `.vlad` mesh against a `Skeleton`.
pub fn auto_skin_mesh(mesh: &Mesh, skeleton: &Skeleton) -> Vec<SkinWeights> {
    let eps = 1e-5_f32;
    let mut out = Vec::with_capacity(mesh.vertices.len());
    let mut scored: Vec<(u16, f32)> = Vec::with_capacity(skeleton.bones.len());

    for v in &mesh.vertices {
        let p = Vec3::from_array(v.position);
        scored.clear();
        for (bi, bone) in skeleton.bones.iter().enumerate() {
            let a = Vec3::from_array(bone.head);
            let b = Vec3::from_array(bone.tail);
            let d2 = dist_sq_point_segment(p, a, b);
            // Inverse-fourth-power falloff gives crisp yet smooth anatomical joints
            let w = 1.0 / (d2 * d2 + eps);
            scored.push((bi as u16, w));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut joints = [0u16; 4];
        let mut weights = [0.0f32; 4];
        let mut sum = 0.0f32;
        for i in 0..4.min(scored.len()) {
            joints[i] = scored[i].0;
            weights[i] = scored[i].1;
            sum += scored[i].1;
        }
        if sum > 0.0 {
            for w in &mut weights {
                *w /= sum;
            }
        } else {
            weights[0] = 1.0;
        }
        out.push(SkinWeights { joints, weights });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn genshin_humanoid_has_21_bones_and_17_vrm_mappings() {
        let skel = Skeleton::genshin_humanoid(1.68);
        assert_eq!(skel.bones.len(), 21);
        let vrm_count = skel.bones.iter().filter(|b| b.vrm_bone.is_some()).count();
        assert_eq!(vrm_count, 17);
        assert_eq!(skel.inverse_bind_matrices().len(), 21);
    }

    #[test]
    fn auto_skin_mesh_produces_normalized_weights() {
        let mut body = Mesh::uv_sphere(0.84, 12, 8);
        body.normalize_height(1.68);
        let skel = Skeleton::genshin_humanoid(1.68);
        let weights = auto_skin_mesh(&body, &skel);
        assert_eq!(weights.len(), body.vertices.len());
        for sw in &weights {
            let sum: f32 = sw.weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4);
            assert!(sw.joints.iter().all(|&j| (j as usize) < skel.bones.len()));
        }
    }
}
