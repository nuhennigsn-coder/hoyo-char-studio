use crate::Mesh;
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// 8 individual facial proportion controls for native Rust anime head/face sculpting.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct FaceProportions {
    /// Jawline width (`< 1.0` sharper V-line, `> 1.0` fuller jaw).
    pub jaw_width: f32,
    /// Chin vertical length (`< 1.0` cute/short, `> 1.0` mature/elegant).
    pub chin_length: f32,
    /// 3/4 silhouette cheek fullness (`> 1.0` softer/rounder cheeks).
    pub cheek_fullness: f32,
    /// Eye socket scale (`> 1.0` larger anime eyes, `< 1.0` sleeker mature/male eyes).
    pub eye_scale: f32,
    /// Nose bridge / tip forward projection along +Z (E-line profile control).
    pub nose_bridge: f32,
    /// Forehead / cranium vertical height.
    pub forehead_height: f32,
    /// Ear scale (`> 1.0` stylized / elf-like ears).
    pub ear_scale: f32,
    /// 2AM / Genshin spherical normal transfer blend (`0.0..1.0`) to eliminate harsh 3D nose shadows.
    pub face_normal_flatten: f32,
}

impl Default for FaceProportions {
    fn default() -> Self {
        Self::genshin_classic()
    }
}

impl FaceProportions {
    /// Classic Genshin Impact heroine face (Lumine / Ganyu / Amber).
    pub fn genshin_classic() -> Self {
        Self {
            jaw_width: 0.96,
            chin_length: 1.00,
            cheek_fullness: 1.04,
            eye_scale: 1.04,
            nose_bridge: 1.00,
            forehead_height: 1.00,
            ear_scale: 1.00,
            face_normal_flatten: 0.55,
        }
    }

    /// Elegant HSR 5-star face (Black Swan / Castorice / Kafka).
    pub fn hsr_elegant() -> Self {
        Self {
            jaw_width: 0.90,
            chin_length: 1.08,
            cheek_fullness: 0.96,
            eye_scale: 0.98,
            nose_bridge: 1.06,
            forehead_height: 1.02,
            ear_scale: 1.00,
            face_normal_flatten: 0.60,
        }
    }

    /// Petite / cute face (Clara / Nahida / Klee-teen).
    pub fn chibi_petite() -> Self {
        Self {
            jaw_width: 1.04,
            chin_length: 0.88,
            cheek_fullness: 1.14,
            eye_scale: 1.12,
            nose_bridge: 0.92,
            forehead_height: 1.04,
            ear_scale: 1.04,
            face_normal_flatten: 0.65,
        }
    }

    /// Sharp / cool face (Acheron / Arlecchino / Rosaria).
    pub fn cool_sharp() -> Self {
        Self {
            jaw_width: 0.86,
            chin_length: 1.10,
            cheek_fullness: 0.92,
            eye_scale: 0.94,
            nose_bridge: 1.08,
            forehead_height: 1.00,
            ear_scale: 0.98,
            face_normal_flatten: 0.50,
        }
    }

    /// Stylized anime male face (Dan Heng / Zhongli / Aventurine).
    pub fn anime_male() -> Self {
        Self {
            jaw_width: 1.08,
            chin_length: 1.14,
            cheek_fullness: 0.90,
            eye_scale: 0.88,
            nose_bridge: 1.14,
            forehead_height: 1.02,
            ear_scale: 1.02,
            face_normal_flatten: 0.45,
        }
    }

    pub fn from_preset(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "genshin_classic" => Some(Self::genshin_classic()),
            "hsr_elegant" => Some(Self::hsr_elegant()),
            "chibi_petite" => Some(Self::chibi_petite()),
            "cool_sharp" => Some(Self::cool_sharp()),
            "anime_male" => Some(Self::anime_male()),
            _ => None,
        }
    }
}

fn gauss(v: f32, center: f32, sigma: f32) -> f32 {
    let d = (v - center) / sigma.max(1e-5);
    (-0.5 * d * d).exp()
}

/// Native Rust organic anime face sculptor.
/// Automatically detects the head region (either a standalone head mesh or the top 15% of a full body)
/// and applies smooth, seam-free facial proportion sculpting + optional Genshin spherical normal transfer.
pub fn sculpt_anime_face(mesh: &Mesh, props: &FaceProportions) -> Mesh {
    let mut out = mesh.clone();
    if out.vertices.is_empty() {
        return out;
    }

    let (min_b, max_b) = out.bounds();
    let total_h = (max_b.y - min_b.y).max(1e-4);

    // Detect if this is a full-body mesh (> 0.6 m tall) or a standalone head mesh
    let (head_min_y, head_max_y) = if total_h > 0.60 {
        (min_b.y + total_h * 0.84, max_b.y)
    } else {
        (min_b.y, max_b.y)
    };
    let head_h = (head_max_y - head_min_y).max(0.05);
    let head_center = Vec3::new(0.0, head_min_y + head_h * 0.50, 0.0);

    let p_jaw = props.jaw_width.clamp(0.75, 1.25);
    let p_chin = props.chin_length.clamp(0.75, 1.25);
    let p_cheek = props.cheek_fullness.clamp(0.80, 1.25);
    let p_eye = props.eye_scale.clamp(0.80, 1.22);
    let p_nose = props.nose_bridge.clamp(0.80, 1.25);
    let p_forehead = props.forehead_height.clamp(0.85, 1.20);
    let p_ear = props.ear_scale.clamp(0.80, 1.35);

    for v in &mut out.vertices {
        let (mut px, mut py, mut pz) = (v.position[0], v.position[1], v.position[2]);
        if py < head_min_y - head_h * 0.05 {
            continue;
        }
        // Normalized head height: 0.0 = chin/neck base, 0.45 = eyes/nose, 1.0 = crown
        let hy = ((py - head_min_y) / head_h).clamp(0.0, 1.0);
        let head_mask = ((py - (head_min_y - head_h * 0.05)) / (head_h * 0.12)).clamp(0.0, 1.0);
        let ax = px.abs() / head_h;

        // 1. Jaw width (lower third of head)
        let w_jaw = gauss(hy, 0.22, 0.12) * head_mask;
        if w_jaw > 1e-4 && (p_jaw - 1.0).abs() > 1e-4 {
            px *= 1.0 + (p_jaw - 1.0) * w_jaw;
        }

        // 2. Chin length (pulls chin tip smoothly along -Y)
        let w_chin = gauss(hy, 0.10, 0.09) * head_mask * (1.0 - (ax / 0.35).clamp(0.0, 1.0));
        if w_chin > 1e-4 && (p_chin - 1.0).abs() > 1e-4 {
            py -= (p_chin - 1.0) * head_h * 0.08 * w_chin;
        }

        // 3. 3/4 Cheek fullness (front-lateral mid-face)
        let w_cheek = gauss(hy, 0.32, 0.11) * head_mask * if pz > 0.0 { 1.0 } else { 0.0 };
        if w_cheek > 1e-4 && (p_cheek - 1.0).abs() > 1e-4 {
            let delta = (p_cheek - 1.0) * w_cheek;
            px *= 1.0 + delta * 0.55;
            pz += pz * delta * 0.30;
        }

        // 4. Eye socket scale (around left/right eye centers)
        if pz > 0.02 * head_h && (p_eye - 1.0).abs() > 1e-4 {
            let eye_y = head_min_y + head_h * 0.44;
            let eye_x = if px >= 0.0 { 0.18 * head_h } else { -0.18 * head_h };
            let dx = px - eye_x;
            let dy = py - eye_y;
            let dist = (dx * dx + dy * dy).sqrt() / head_h;
            let w_eye = gauss(dist, 0.0, 0.11) * head_mask;
            if w_eye > 1e-4 {
                let k = 1.0 + (p_eye - 1.0) * w_eye * 0.55;
                px = eye_x + dx * k;
                py = eye_y + dy * k;
            }
        }

        // 5. Nose bridge / tip projection (+Z on center-front)
        if pz > 0.03 * head_h && ax < 0.12 && (p_nose - 1.0).abs() > 1e-4 {
            let w_nose = gauss(hy, 0.38, 0.07) * (1.0 - ax / 0.12) * head_mask;
            pz += (p_nose - 1.0) * head_h * 0.045 * w_nose;
        }

        // 6. Forehead / cranium height
        let w_fore = ((hy - 0.58) / 0.25).clamp(0.0, 1.0) * head_mask;
        if w_fore > 1e-4 && (p_forehead - 1.0).abs() > 1e-4 {
            py += (p_forehead - 1.0) * head_h * 0.12 * w_fore;
        }

        // 7. Ear scale (lateral sides around mid-head)
        if ax > 0.36 && (p_ear - 1.0).abs() > 1e-4 {
            let w_ear = gauss(hy, 0.40, 0.12) * ((ax - 0.36) / 0.08).clamp(0.0, 1.0) * head_mask;
            px *= 1.0 + (p_ear - 1.0) * w_ear * 0.5;
            py += (p_ear - 1.0) * head_h * 0.04 * w_ear;
        }

        v.position = [px, py, pz];
    }

    // Recompute true area-weighted 3D vertex normals
    let mut accum = vec![Vec3::ZERO; out.vertices.len()];
    for tri in out.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 < out.vertices.len() && i1 < out.vertices.len() && i2 < out.vertices.len() {
            let p0 = Vec3::from_array(out.vertices[i0].position);
            let p1 = Vec3::from_array(out.vertices[i1].position);
            let p2 = Vec3::from_array(out.vertices[i2].position);
            let fnrm = (p1 - p0).cross(p2 - p0);
            accum[i0] += fnrm;
            accum[i1] += fnrm;
            accum[i2] += fnrm;
        }
    }
    let flatten = props.face_normal_flatten.clamp(0.0, 1.0);
    // 1. Set pure geometric normals first and compute crack-free smooth_normals for Inverted Hull
    for (v, n) in out.vertices.iter_mut().zip(accum.iter()) {
        let geo_n = if n.length_squared() > 1e-10 {
            n.normalize()
        } else {
            Vec3::Y
        };
        v.normal = geo_n.to_array();
    }
    out.compute_smooth_normals();

    // 2. Apply 2AM/Genshin stylized spherical normal transfer ONLY to shading normal (never corrupting smooth_normal)
    //    and attenuate outline thickness alpha on the front face so outlines stay delicate (never masking the face!)
    for v in &mut out.vertices {
        if v.position[1] >= head_min_y && v.position[2] > 0.0 {
            let geo_n = Vec3::from_array(v.normal);
            if flatten > 1e-4 {
                let sphere_n = (Vec3::from_array(v.position) - head_center).normalize_or_zero();
                if geo_n.dot(sphere_n) > 0.2 {
                    v.normal = geo_n.lerp(sphere_n, flatten * 0.65).normalize_or_zero().to_array();
                }
            }
            // Delicate Genshin facial outline weight (0.25 on front face, full 1.0 on silhouette/body)
            v.color[3] = v.color[3].min(0.25);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_five_face_presets_resolve() {
        for name in [
            "genshin_classic",
            "hsr_elegant",
            "chibi_petite",
            "cool_sharp",
            "anime_male",
        ] {
            assert!(FaceProportions::from_preset(name).is_some());
        }
    }

    #[test]
    fn sculpt_anime_face_preserves_unit_normals() {
        let head = Mesh::uv_sphere(0.11, 16, 12);
        let sculpted = sculpt_anime_face(&head, &FaceProportions::hsr_elegant());
        assert_eq!(sculpted.vertices.len(), head.vertices.len());
        for v in &sculpted.vertices {
            let len = Vec3::from_array(v.normal).length();
            assert!((len - 1.0).abs() < 1e-3);
        }
    }
}
