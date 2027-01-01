pub mod accessories;
pub mod cull_budget;
pub mod stress_pose;
pub use accessories::{
    generate_baroque_bow, generate_button_metal, generate_catenary_chain, generate_vision_brooch,
    snap_mesh_to_surface,
};
pub use cull_budget::{
    analyze_focal_poly_budget, cull_hidden_skin_triangles, CullReport, FocalBudgetReport,
    ZoneBudget,
};
pub use stress_pose::{
    deform_mesh_for_pose, run_stress_pose_qa, PoseQaResult, StressPosePreset, StressPoseSuiteReport,
};

use glam::Vec3;
use hcs_core::Mesh;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug)]
struct Aabb {
    min: Vec3,
    max: Vec3,
}

impl Aabb {
    fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    fn expand_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    fn expand_aabb(&mut self, other: Aabb) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    fn dist_sq_to_point(&self, p: Vec3) -> f32 {
        let clamped = p.clamp(self.min, self.max);
        (p - clamped).length_squared()
    }
}

#[derive(Clone, Copy, Debug)]
struct Tri {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    normal: Vec3,
    centroid: Vec3,
    aabb: Aabb,
}

enum BvhNode {
    Leaf {
        aabb: Aabb,
        tris: Vec<Tri>,
    },
    Branch {
        aabb: Aabb,
        left: Box<BvhNode>,
        right: Box<BvhNode>,
    },
}

/// Fast AABB Bounding Volume Hierarchy over mesh triangles for closest-point queries.
pub struct TriBvh {
    root: Option<BvhNode>,
}

impl TriBvh {
    pub fn build(mesh: &Mesh) -> Self {
        let mut tris = Vec::with_capacity(mesh.indices.len() / 3);
        for chunk in mesh.indices.chunks_exact(3) {
            let (i0, i1, i2) = (chunk[0] as usize, chunk[1] as usize, chunk[2] as usize);
            if i0 >= mesh.vertices.len() || i1 >= mesh.vertices.len() || i2 >= mesh.vertices.len() {
                continue;
            }
            let a = Vec3::from_array(mesh.vertices[i0].position);
            let b = Vec3::from_array(mesh.vertices[i1].position);
            let c = Vec3::from_array(mesh.vertices[i2].position);
            let normal = (b - a).cross(c - a).normalize_or_zero();
            if normal.length_squared() < 1e-8 {
                continue;
            }
            let mut aabb = Aabb::empty();
            aabb.expand_point(a);
            aabb.expand_point(b);
            aabb.expand_point(c);
            tris.push(Tri {
                a,
                b,
                c,
                normal,
                centroid: (a + b + c) / 3.0,
                aabb,
            });
        }
        let root = if tris.is_empty() {
            None
        } else {
            Some(build_node(tris))
        };
        Self { root }
    }

    /// Finds the closest point and triangle normal on the mesh within `max_dist`.
    pub fn closest_point(&self, p: Vec3, max_dist: f32) -> Option<(Vec3, Vec3, f32)> {
        let root = self.root.as_ref()?;
        let mut best_d2 = max_dist * max_dist;
        let mut best: Option<(Vec3, Vec3)> = None;
        query_node(root, p, &mut best_d2, &mut best);
        best.map(|(pt, n)| (pt, n, best_d2.sqrt()))
    }
}

fn build_node(mut tris: Vec<Tri>) -> BvhNode {
    let mut aabb = Aabb::empty();
    for t in &tris {
        aabb.expand_aabb(t.aabb);
    }
    if tris.len() <= 8 {
        return BvhNode::Leaf { aabb, tris };
    }
    let extent = aabb.max - aabb.min;
    let axis = if extent.x >= extent.y && extent.x >= extent.z {
        0
    } else if extent.y >= extent.z {
        1
    } else {
        2
    };
    let mid = tris.len() / 2;
    tris.select_nth_unstable_by(mid, |a, b| {
        a.centroid[axis]
            .partial_cmp(&b.centroid[axis])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let right_tris = tris.split_off(mid);
    let left = Box::new(build_node(tris));
    let right = Box::new(build_node(right_tris));
    BvhNode::Branch { aabb, left, right }
}

fn query_node(node: &BvhNode, p: Vec3, best_d2: &mut f32, best: &mut Option<(Vec3, Vec3)>) {
    match node {
        BvhNode::Leaf { aabb, tris } => {
            if aabb.dist_sq_to_point(p) > *best_d2 {
                return;
            }
            for t in tris {
                let cp = closest_point_on_triangle(p, t.a, t.b, t.c);
                let d2 = (p - cp).length_squared();
                if d2 < *best_d2 {
                    *best_d2 = d2;
                    *best = Some((cp, t.normal));
                }
            }
        }
        BvhNode::Branch { aabb, left, right } => {
            if aabb.dist_sq_to_point(p) > *best_d2 {
                return;
            }
            let dl = node_aabb(left).dist_sq_to_point(p);
            let dr = node_aabb(right).dist_sq_to_point(p);
            if dl < dr {
                if dl <= *best_d2 {
                    query_node(left, p, best_d2, best);
                }
                if dr <= *best_d2 {
                    query_node(right, p, best_d2, best);
                }
            } else {
                if dr <= *best_d2 {
                    query_node(right, p, best_d2, best);
                }
                if dl <= *best_d2 {
                    query_node(left, p, best_d2, best);
                }
            }
        }
    }
}

fn node_aabb(node: &BvhNode) -> Aabb {
    match node {
        BvhNode::Leaf { aabb, .. } | BvhNode::Branch { aabb, .. } => *aabb,
    }
}

/// Closest point on triangle `(a, b, c)` to point `p` (Ericson, Real-Time Collision Detection).
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClipHit {
    pub skin_vertex_index: u32,
    pub cloth_mesh: String,
    pub body_zone: String,
    pub position: [f32; 3],
    pub penetration_mm: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClipReport {
    pub skin_mesh: String,
    pub cloth_mesh: String,
    pub checked_vertices: usize,
    pub clipping_vertices: usize,
    pub max_penetration_mm: f32,
    pub suggested_pushout_mm: f32,
    pub sample_hits: Vec<ClipHit>,
}

/// Detects skin vertices poking through a cloth mesh within `proximity_m` (e.g. `0.015` = 15 mm).
/// Rejects opposite-wall bleed-through by requiring aligned normals (`dot > 0.25`).
pub fn detect_skin_cloth_clipping(
    skin: &Mesh,
    cloth: &Mesh,
    proximity_m: f32,
) -> ClipReport {
    let bvh = TriBvh::build(cloth);
    let (smin, smax) = skin.bounds();
    let height = (smax.y - smin.y).max(1e-4);

    let mut hits = Vec::new();
    let mut max_pen_mm = 0.0f32;
    let mut clip_count = 0usize;

    for (vi, v) in skin.vertices.iter().enumerate() {
        let p = Vec3::from_array(v.position);
        let sn = Vec3::from_array(v.normal).normalize_or_zero();

        if let Some((cp, cn, _dist)) = bvh.closest_point(p, proximity_m) {
            // Only flag when skin normal and cloth normal face the same general direction
            // (prevents false positives against the back wall of a thin sleeve/skirt)
            if sn.dot(cn) < 0.25 {
                continue;
            }
            let signed_out = (p - cp).dot(cn);
            if signed_out > 0.0002 {
                // Skin poked > 0.2 mm outside the cloth surface
                clip_count += 1;
                let pen_mm = signed_out * 1000.0;
                if pen_mm > max_pen_mm {
                    max_pen_mm = pen_mm;
                }
                if hits.len() < 16 {
                    let rel_y = ((p.y - smin.y) / height).clamp(0.0, 1.0);
                    hits.push(ClipHit {
                        skin_vertex_index: vi as u32,
                        cloth_mesh: cloth.name.clone(),
                        body_zone: classify_body_zone(rel_y).to_string(),
                        position: v.position,
                        penetration_mm: pen_mm,
                    });
                }
            }
        }
    }

    let suggested_pushout_mm = if clip_count > 0 {
        max_pen_mm + 1.5
    } else {
        0.0
    };

    ClipReport {
        skin_mesh: skin.name.clone(),
        cloth_mesh: cloth.name.clone(),
        checked_vertices: skin.vertices.len(),
        clipping_vertices: clip_count,
        max_penetration_mm: max_pen_mm,
        suggested_pushout_mm,
        sample_hits: hits,
    }
}

/// Non-destructive auto-repair: pushes cloth vertices outward along `smooth_normal` by `offset_m`.
pub fn pushout_cloth(cloth: &mut Mesh, offset_m: f32) {
    for v in &mut cloth.vertices {
        let p = Vec3::from_array(v.position);
        let n = Vec3::from_array(v.smooth_normal).normalize_or_zero();
        v.position = (p + n * offset_m).to_array();
    }
}

fn classify_body_zone(rel_y: f32) -> &'static str {
    if rel_y > 0.85 {
        "head/neck"
    } else if rel_y > 0.68 {
        "chest/shoulders"
    } else if rel_y > 0.50 {
        "waist/hips"
    } else if rel_y > 0.28 {
        "thighs"
    } else {
        "calves/feet"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_cloth_outside_skin_reports_zero_clips() {
        let skin = Mesh::uv_sphere(0.40, 16, 12);
        let cloth = Mesh::uv_sphere(0.42, 16, 12); // 20 mm outside skin
        let report = detect_skin_cloth_clipping(&skin, &cloth, 0.03);
        assert_eq!(report.clipping_vertices, 0);
    }

    #[test]
    fn poking_skin_is_detected_and_fixed_by_pushout() {
        let skin = Mesh::uv_sphere(0.404, 16, 12); // 4 mm outside cloth
        let mut cloth = Mesh::uv_sphere(0.400, 16, 12);

        let before = detect_skin_cloth_clipping(&skin, &cloth, 0.02);
        assert!(before.clipping_vertices > 0);
        assert!((before.max_penetration_mm - 4.0).abs() < 1.5);

        pushout_cloth(&mut cloth, before.suggested_pushout_mm / 1000.0);
        let after = detect_skin_cloth_clipping(&skin, &cloth, 0.02);
        assert_eq!(after.clipping_vertices, 0);
    }
}
