use crate::Mesh;
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// 12 individual anatomical proportion controls for native Rust anime body sculpting.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BodyProportions {
    pub height_m: f32,
    pub head_scale: f32,
    pub shoulder_width: f32,
    pub arm_thickness: f32,
    pub bust_scale: f32,
    pub waist_scale: f32,
    pub hip_scale: f32,
    pub glute_scale: f32,
    pub thigh_scale: f32,
    pub calf_scale: f32,
    pub leg_length: f32,
    pub s_curve_strength: f32,
}

impl Default for BodyProportions {
    fn default() -> Self {
        Self::medium_female()
    }
}

impl BodyProportions {
    pub fn tall_female() -> Self {
        Self {
            height_m: 1.68,
            head_scale: 0.94,
            shoulder_width: 1.00,
            arm_thickness: 0.95,
            bust_scale: 1.02,
            waist_scale: 0.96,
            hip_scale: 1.02,
            glute_scale: 1.04,
            thigh_scale: 0.98,
            calf_scale: 0.96,
            leg_length: 1.04,
            s_curve_strength: 1.0,
        }
    }

    pub fn medium_female() -> Self {
        Self {
            height_m: 1.58,
            head_scale: 1.00,
            shoulder_width: 0.98,
            arm_thickness: 0.96,
            bust_scale: 0.96,
            waist_scale: 0.98,
            hip_scale: 0.98,
            glute_scale: 0.98,
            thigh_scale: 0.98,
            calf_scale: 0.98,
            leg_length: 1.00,
            s_curve_strength: 0.9,
        }
    }

    pub fn short_female() -> Self {
        Self {
            height_m: 1.42,
            head_scale: 1.08,
            shoulder_width: 0.94,
            arm_thickness: 0.95,
            bust_scale: 0.88,
            waist_scale: 1.02,
            hip_scale: 0.94,
            glute_scale: 0.94,
            thigh_scale: 0.96,
            calf_scale: 0.98,
            leg_length: 0.96,
            s_curve_strength: 0.8,
        }
    }

    pub fn short_curvy() -> Self {
        Self {
            height_m: 1.45,
            head_scale: 1.04,
            shoulder_width: 0.96,
            arm_thickness: 0.98,
            bust_scale: 1.14,
            waist_scale: 0.94,
            hip_scale: 1.07,
            glute_scale: 1.16,
            thigh_scale: 1.06,
            calf_scale: 0.98,
            leg_length: 0.98,
            s_curve_strength: 1.05,
        }
    }

    pub fn tall_curvy() -> Self {
        Self {
            height_m: 1.70,
            head_scale: 0.94,
            shoulder_width: 1.00,
            arm_thickness: 0.98,
            bust_scale: 1.16,
            waist_scale: 0.92,
            hip_scale: 1.08,
            glute_scale: 1.16,
            thigh_scale: 1.05,
            calf_scale: 0.96,
            leg_length: 1.04,
            s_curve_strength: 1.1,
        }
    }

    pub fn athletic_slim() -> Self {
        Self {
            height_m: 1.64,
            head_scale: 0.96,
            shoulder_width: 1.05,
            arm_thickness: 1.02,
            bust_scale: 0.72,
            waist_scale: 0.96,
            hip_scale: 0.96,
            glute_scale: 0.92,
            thigh_scale: 0.96,
            calf_scale: 0.98,
            leg_length: 1.03,
            s_curve_strength: 0.85,
        }
    }

    /// Tall, slender woman with small chest (1.72 m, natural athletic anime silhouette).
    pub fn tall_slender() -> Self {
        Self {
            height_m: 1.72,
            head_scale: 0.93,
            shoulder_width: 0.98,
            arm_thickness: 0.94,
            bust_scale: 0.52,
            waist_scale: 0.98,
            hip_scale: 0.92,
            glute_scale: 0.82,
            thigh_scale: 0.92,
            calf_scale: 0.94,
            leg_length: 1.05,
            s_curve_strength: 0.80,
        }
    }

    pub fn from_preset(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "tall_female" => Some(Self::tall_female()),
            "medium_female" => Some(Self::medium_female()),
            "short_female" => Some(Self::short_female()),
            "short_curvy" => Some(Self::short_curvy()),
            "tall_curvy" => Some(Self::tall_curvy()),
            "athletic_slim" => Some(Self::athletic_slim()),
            "tall_slender" => Some(Self::tall_slender()),
            _ => None,
        }
    }
}

fn gauss(v: f32, center: f32, sigma: f32) -> f32 {
    let d = (v - center) / sigma.max(1e-5);
    (-0.5 * d * d).exp()
}

/// Native Rust organic anime body sculptor with safe anatomical clamping,
/// 2AM S-curve posture, cleavage-valley bust shaping, bilateral glute cleft,
/// and true area-weighted 3D vertex normal + smooth normal recomputation.
pub fn sculpt_anime_body(base: &Mesh, props: &BodyProportions) -> Mesh {
    let mut out = base.clone();
    if out.vertices.is_empty() {
        return out;
    }

    let h = props.height_m.clamp(1.25, 1.90);
    let p_head = props.head_scale.clamp(0.85, 1.20);
    let p_shld = props.shoulder_width.clamp(0.85, 1.20);
    let p_arm = props.arm_thickness.clamp(0.80, 1.25);
    let p_bust = props.bust_scale.clamp(0.45, 1.18);
    let p_waist = props.waist_scale.clamp(0.82, 1.20);
    let p_hip = props.hip_scale.clamp(0.85, 1.18);
    let p_glute = props.glute_scale.clamp(0.65, 1.18);
    let p_thigh = props.thigh_scale.clamp(0.82, 1.18);
    let p_calf = props.calf_scale.clamp(0.82, 1.18);
    let p_leg = props.leg_length.clamp(0.90, 1.12);
    let p_scurve = props.s_curve_strength.clamp(0.0, 1.3);

    let (min_b, max_b) = out.bounds();
    let min_y = min_b.y;
    let orig_h = (max_b.y - min_b.y).max(1e-4);
    let scale_h = h / orig_h;
    let head_pivot_y = 0.855 * h;

    for v in &mut out.vertices {
        let (x, y, z) = (v.position[0], v.position[1], v.position[2]);
        let ny = (y - min_y) / orig_h;
        let ax = x.abs() / orig_h;

        let mut px = x * scale_h;
        let mut py = (y - min_y) * scale_h;
        let mut pz = z * scale_h;

        // 0. Leg-to-torso ratio
        if (p_leg - 1.0).abs() > 1e-4 {
            let pelvis_ny = 0.51;
            if ny < pelvis_ny {
                py *= p_leg;
            } else {
                let new_pelvis_y = pelvis_ny * h * p_leg;
                let t_up = (ny - pelvis_ny) / (1.0 - pelvis_ny).max(1e-4);
                py = new_pelvis_y + t_up * (h - new_pelvis_y);
            }
        }

        // 1. Head scale around neck pivot
        let w_head = ((ny - 0.83) / 0.04).clamp(0.0, 1.0);
        if w_head > 1e-4 && (p_head - 1.0).abs() > 1e-4 {
            let s_hd = 1.0 + (p_head - 1.0) * w_head;
            px *= s_hd;
            pz *= s_hd;
            py = head_pivot_y + (py - head_pivot_y) * s_hd;
        }

        // 2. 2AM Anatomical S-Curve Spine
        if p_scurve > 1e-4 {
            let s_off = (0.006 * gauss(ny, 0.72, 0.08)
                - 0.005 * gauss(ny, 0.60, 0.06)
                - 0.005 * gauss(ny, 0.50, 0.07))
                * h
                * p_scurve;
            pz += s_off;
        }

        let torso_mask = 1.0 - ((ax - 0.10) / 0.04).clamp(0.0, 1.0);
        let arm_mask = if (0.42..=0.85).contains(&ny) {
            ((ax - 0.12) / 0.04).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // 3. Shoulders & Arms
        let w_shld = gauss(ny, 0.79, 0.05);
        if w_shld > 1e-4 && (p_shld - 1.0).abs() > 1e-4 {
            px *= 1.0 + (p_shld - 1.0) * w_shld;
        }
        if arm_mask > 1e-4 && (p_arm - 1.0).abs() > 1e-4 {
            let arm_cy = 0.785 * h;
            let k = 1.0 + (p_arm - 1.0) * arm_mask * 0.6;
            py = arm_cy + (py - arm_cy) * k;
            pz *= k;
        }

        // 4. Bust with recessed sternum cleavage valley
        let w_bust = gauss(ny, 0.720, 0.046) * torso_mask * if pz > 0.0 { 1.0 } else { 0.0 };
        if w_bust > 1e-4 && (p_bust - 1.0).abs() > 1e-4 {
            let cleavage = 1.0 - 0.55 * (-(px / (0.022 * h)).powi(2)).exp();
            let delta = (p_bust - 1.0) * w_bust * cleavage;
            pz += pz * delta * 0.85;
            px += px * delta * 0.16;
            py -= h * 0.006 * delta.max(0.0);
        }

        // 5. Waist
        let w_waist = gauss(ny, 0.625, 0.042) * torso_mask;
        if w_waist > 1e-4 && (p_waist - 1.0).abs() > 1e-4 {
            let delta = (p_waist - 1.0) * w_waist;
            px *= 1.0 + delta;
            pz *= 1.0 + delta * 0.65;
        }

        // 6. Glutes & Hips
        let w_glute = gauss(ny, 0.512, 0.056) * torso_mask * if pz < 0.0 { 1.0 } else { 0.0 };
        if w_glute > 1e-4 && (p_glute - 1.0).abs() > 1e-4 {
            let cleft = 1.0 - 0.35 * (-(px / (0.018 * h)).powi(2)).exp();
            let delta = (p_glute - 1.0) * w_glute * cleft;
            pz += pz * delta * 0.88;
            px += px * delta * 0.15;
        }

        let w_hip = gauss(ny, 0.510, 0.060) * torso_mask;
        if w_hip > 1e-4 && (p_hip - 1.0).abs() > 1e-4 {
            px *= 1.0 + (p_hip - 1.0) * w_hip;
        }

        // 7. Thighs & Calves
        if ny < 0.49 && (p_thigh - 1.0).abs() > 1e-4 {
            let delta = (p_thigh - 1.0) * gauss(ny, 0.39, 0.075);
            px *= 1.0 + delta * 0.55;
            pz *= 1.0 + delta * 0.55;
        }
        if ny < 0.27 && (p_calf - 1.0).abs() > 1e-4 {
            let delta = (p_calf - 1.0) * gauss(ny, 0.17, 0.065);
            px *= 1.0 + delta * 0.50;
            pz *= 1.0 + delta * 0.50;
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
    for (v, n) in out.vertices.iter_mut().zip(accum.into_iter()) {
        let unit = if n.length_squared() > 1e-10 {
            n.normalize()
        } else {
            Vec3::Y
        };
        v.normal = unit.to_array();
    }
    out.compute_smooth_normals();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sculpt_anime_body_scales_height_and_recomputes_unit_normals() {
        let mut base = Mesh::uv_sphere(0.75, 16, 12);
        base.normalize_height(1.68);
        let sculpted = sculpt_anime_body(&base, &BodyProportions::short_curvy());
        let (lo, hi) = sculpted.bounds();
        assert!((hi.y - lo.y - 1.45).abs() < 0.06);
        for v in &sculpted.vertices {
            let len = Vec3::from_array(v.normal).length();
            assert!((len - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn all_six_body_presets_resolve() {
        for name in [
            "tall_female",
            "medium_female",
            "short_female",
            "short_curvy",
            "tall_curvy",
            "athletic_slim",
        ] {
            assert!(BodyProportions::from_preset(name).is_some());
        }
    }
}
