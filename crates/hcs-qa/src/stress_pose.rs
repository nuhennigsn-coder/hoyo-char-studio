use glam::{Mat3, Vec3};
use hcs_core::Mesh;
use serde::{Deserialize, Serialize};

use crate::{detect_skin_cloth_clipping, ClipReport};

/// 6 canonical HoYoverse / 3D anime QA stress poses for automated clipping & deformation checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StressPosePreset {
    /// Baseline neutral A-pose (0°).
    RestAPose,
    /// Horizontal T-pose (arms +45° up from A-pose).
    TPose,
    /// Arms raised overhead (+120° from A-pose) — tests sleeves, shoulders, and armpits.
    ArmsOverhead,
    /// Deep squat / sit (hips dropped, thighs flexed forward, knees bent) — tests skirts & shorts.
    DeepSquat,
    /// High front kick (right leg raised 80° forward) — tests skirt slits & thigh-highs.
    HighKick,
    /// Upper torso twist 38° — tests waistbands, obi sashes, ribbons, and chest armor.
    TorsoTwist,
}

impl StressPosePreset {
    pub const ALL: [StressPosePreset; 6] = [
        StressPosePreset::RestAPose,
        StressPosePreset::TPose,
        StressPosePreset::ArmsOverhead,
        StressPosePreset::DeepSquat,
        StressPosePreset::HighKick,
        StressPosePreset::TorsoTwist,
    ];

    pub fn name(&self) -> &'static str {
        match self {
            StressPosePreset::RestAPose => "rest_a_pose",
            StressPosePreset::TPose => "t_pose",
            StressPosePreset::ArmsOverhead => "arms_overhead",
            StressPosePreset::DeepSquat => "deep_squat",
            StressPosePreset::HighKick => "high_kick",
            StressPosePreset::TorsoTwist => "torso_twist",
        }
    }

    pub fn focus_area(&self) -> &'static str {
        match self {
            StressPosePreset::RestAPose => "baseline rest fit",
            StressPosePreset::TPose => "shoulder & underarm seam",
            StressPosePreset::ArmsOverhead => "armpit, shoulder pads & sleeves",
            StressPosePreset::DeepSquat => "skirt, pelvis & thigh stretch",
            StressPosePreset::HighKick => "front skirt slit & thigh-highs",
            StressPosePreset::TorsoTwist => "waistband, obi, chest & ribbons",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PoseQaResult {
    pub pose: String,
    pub focus_area: String,
    pub total_clipping_verts: usize,
    pub max_penetration_mm: f32,
    pub passed: bool,
    pub per_cloth: Vec<ClipReport>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StressPoseSuiteReport {
    pub character_height_m: f32,
    pub poses_tested: usize,
    pub poses_passed: usize,
    pub overall_passed: bool,
    pub results: Vec<PoseQaResult>,
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn rotate_around_pivot(p: Vec3, pivot: Vec3, rot: Mat3) -> Vec3 {
    pivot + rot * (p - pivot)
}

/// Applies a smooth anatomical stress-pose deformation to a mesh (works on unrigged `.vlad` meshes).
pub fn deform_mesh_for_pose(mesh: &Mesh, preset: StressPosePreset, height: f32) -> Mesh {
    let mut out = mesh.clone();
    if preset == StressPosePreset::RestAPose {
        return out;
    }

    let h = height.max(0.5);
    let shoulder_y = 0.81 * h;
    let shoulder_x = 0.11 * h;
    let hip_y = 0.52 * h;
    let hip_x = 0.06 * h;
    let waist_y = 0.62 * h;

    for v in &mut out.vertices {
        let p = Vec3::from_array(v.position);
        let n = Vec3::from_array(v.normal);
        let (new_p, new_n) = match preset {
            StressPosePreset::RestAPose => (p, n),
            StressPosePreset::TPose | StressPosePreset::ArmsOverhead => {
                let angle = if preset == StressPosePreset::TPose {
                    42.0_f32.to_radians()
                } else {
                    115.0_f32.to_radians()
                };
                let abs_x = p.x.abs();
                let arm_w = smoothstep(shoulder_x * 0.85, shoulder_x * 1.45, abs_x)
                    * smoothstep(hip_y, shoulder_y * 0.92, p.y);
                if arm_w > 1e-4 {
                    let sign = if p.x >= 0.0 { 1.0 } else { -1.0 };
                    let pivot = Vec3::new(sign * shoulder_x, shoulder_y, 0.0);
                    let rot = Mat3::from_rotation_z(sign * angle * arm_w);
                    (rotate_around_pivot(p, pivot, rot), (rot * n).normalize_or_zero())
                } else {
                    (p, n)
                }
            }
            StressPosePreset::DeepSquat => {
                // Thighs rotate forward around hips, lower legs bend back, hips drop slightly.
                let leg_w = smoothstep(hip_y + 0.04 * h, hip_y - 0.06 * h, p.y);
                let drop = Vec3::new(0.0, -0.14 * h * (1.0 - leg_w * 0.35), 0.0);
                if leg_w > 1e-4 {
                    let pivot = Vec3::new(p.x.clamp(-hip_x, hip_x), hip_y, 0.0);
                    let rot = Mat3::from_rotation_x(-65.0_f32.to_radians() * leg_w);
                    let rp = rotate_around_pivot(p, pivot, rot) + drop;
                    (rp, (rot * n).normalize_or_zero())
                } else {
                    (p + drop, n)
                }
            }
            StressPosePreset::HighKick => {
                // Right leg (x < 0) kicks 78° forward.
                let right_w = smoothstep(0.01 * h, -0.04 * h, p.x);
                let leg_w = smoothstep(hip_y + 0.03 * h, hip_y - 0.05 * h, p.y) * right_w;
                if leg_w > 1e-4 {
                    let pivot = Vec3::new(-hip_x, hip_y, 0.0);
                    let rot = Mat3::from_rotation_x(-78.0_f32.to_radians() * leg_w);
                    (rotate_around_pivot(p, pivot, rot), (rot * n).normalize_or_zero())
                } else {
                    (p, n)
                }
            }
            StressPosePreset::TorsoTwist => {
                // Upper torso twists 38° around Y above the waist.
                let twist_w = smoothstep(hip_y, waist_y + 0.16 * h, p.y);
                if twist_w > 1e-4 {
                    let rot = Mat3::from_rotation_y(38.0_f32.to_radians() * twist_w);
                    let pivot = Vec3::new(0.0, waist_y, 0.0);
                    (rotate_around_pivot(p, pivot, rot), (rot * n).normalize_or_zero())
                } else {
                    (p, n)
                }
            }
        };
        v.position = new_p.to_array();
        v.normal = new_n.to_array();
    }
    out
}

/// Runs skin-vs-cloth clipping QA across all 6 canonical stress poses.
pub fn run_stress_pose_qa(
    body: &Mesh,
    clothes: &[&Mesh],
    height: f32,
    max_dist: f32,
) -> StressPoseSuiteReport {
    let mut results = Vec::with_capacity(StressPosePreset::ALL.len());
    let mut poses_passed = 0usize;

    for preset in StressPosePreset::ALL {
        let posed_body = deform_mesh_for_pose(body, preset, height);

        let mut per_cloth = Vec::with_capacity(clothes.len());
        let mut total_clip = 0usize;
        let mut max_pen_mm = 0.0f32;

        for cloth in clothes {
            let posed_cloth = deform_mesh_for_pose(cloth, preset, height);
            let report = detect_skin_cloth_clipping(&posed_body, &posed_cloth, max_dist);
            total_clip += report.clipping_vertices;
            if report.max_penetration_mm > max_pen_mm {
                max_pen_mm = report.max_penetration_mm;
            }
            per_cloth.push(report);
        }

        let passed = total_clip == 0;
        if passed {
            poses_passed += 1;
        }
        results.push(PoseQaResult {
            pose: preset.name().to_string(),
            focus_area: preset.focus_area().to_string(),
            total_clipping_verts: total_clip,
            max_penetration_mm: max_pen_mm,
            passed,
            per_cloth,
        });
    }

    StressPoseSuiteReport {
        character_height_m: height,
        poses_tested: results.len(),
        poses_passed,
        overall_passed: poses_passed == results.len(),
        results,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stress_pose_suite_runs_all_six_poses() {
        let mut body = Mesh::uv_sphere(0.30, 16, 12);
        body.name = "Body".to_string();
        let mut cloth = Mesh::uv_sphere(0.35, 16, 12);
        cloth.name = "Dress".to_string();
        let report = run_stress_pose_qa(&body, &[&cloth], 1.68, 0.03);
        assert_eq!(report.poses_tested, 6);
        assert!(report.results[0].passed, "Rest A-pose clean outer cloth must pass");
    }

    #[test]
    fn stress_pose_detects_clipping_cloth() {
        let mut body = Mesh::uv_sphere(0.30, 16, 12);
        body.name = "Body".to_string();
        let mut inner_cloth = Mesh::uv_sphere(0.28, 16, 12);
        inner_cloth.name = "TightCloth".to_string();
        let report = run_stress_pose_qa(&body, &[&inner_cloth], 1.68, 0.05);
        assert_eq!(report.poses_tested, 6);
        assert!(!report.overall_passed, "Penetrating cloth must fail stress-pose QA");
    }
}
