use glam::Vec3;
use hcs_core::Mesh;
use serde::{Deserialize, Serialize};

use crate::TriBvh;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CullReport {
    pub skin_mesh: String,
    pub original_triangles: usize,
    pub culled_triangles: usize,
    pub remaining_triangles: usize,
    pub savings_percent: f32,
}

/// 2AM "She's fully modelled under there" — Hidden-Skin Triangle Culler.
/// Removes skin triangles whose 3 vertices are completely occluded behind opaque clothing
/// within `max_cover_dist_m` (e.g. 0.04 m), saving 20–40% triangles and eliminating under-cloth clipping.
pub fn cull_hidden_skin_triangles(
    skin: &Mesh,
    clothes: &[&Mesh],
    max_cover_dist_m: f32,
) -> (Mesh, CullReport) {
    let orig_tris = skin.indices.len() / 3;
    if clothes.is_empty() || orig_tris == 0 {
        return (
            skin.clone(),
            CullReport {
                skin_mesh: skin.name.clone(),
                original_triangles: orig_tris,
                culled_triangles: 0,
                remaining_triangles: orig_tris,
                savings_percent: 0.0,
            },
        );
    }

    let bvhs: Vec<TriBvh> = clothes.iter().map(|c| TriBvh::build(c)).collect();
    let mut covered = vec![false; skin.vertices.len()];

    for (vi, v) in skin.vertices.iter().enumerate() {
        let p = Vec3::from_array(v.position);
        let vn = Vec3::from_array(v.normal).normalize_or_zero();
        for bvh in &bvhs {
            if let Some((cp, _cn, _dist)) = bvh.closest_point(p, max_cover_dist_m) {
                // If the cloth surface sits in front of the skin along the skin's outward normal, it occludes this skin vertex.
                if (cp - p).dot(vn) > 0.001 {
                    covered[vi] = true;
                    break;
                }
            }
        }
    }

    let mut kept_indices = Vec::with_capacity(skin.indices.len());
    let mut culled = 0usize;
    for tri in skin.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a < covered.len()
            && b < covered.len()
            && c < covered.len()
            && covered[a]
            && covered[b]
            && covered[c]
        {
            culled += 1;
        } else {
            kept_indices.extend_from_slice(tri);
        }
    }

    let mut out = skin.clone();
    out.indices = kept_indices;
    let remaining = out.indices.len() / 3;
    let savings = if orig_tris > 0 {
        (culled as f32 / orig_tris as f32) * 100.0
    } else {
        0.0
    };

    (
        out,
        CullReport {
            skin_mesh: skin.name.clone(),
            original_triangles: orig_tris,
            culled_triangles: culled,
            remaining_triangles: remaining,
            savings_percent: (savings * 10.0).round() / 10.0,
        },
    )
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZoneBudget {
    pub zone: String,
    pub triangles: usize,
    pub share_percent: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FocalBudgetReport {
    pub total_triangles: usize,
    pub genshin_budget_ok: bool,
    pub zones: Vec<ZoneBudget>,
    pub recommendations: Vec<String>,
}

/// 2AM "Double The Budget for 'Those' Areas" — Focal Poly-Budget Analyzer.
/// Categorizes triangles across canonical HoYoverse focal zones (face/eyes, hair, torso/cloth, legs)
/// and flags budget imbalances against AAA gacha standards (<= 120k total tris).
pub fn analyze_focal_poly_budget(meshes: &[Mesh]) -> FocalBudgetReport {
    let mut face_eyes = 0usize;
    let mut hair = 0usize;
    let mut cloth = 0usize;
    let mut body_other = 0usize;

    for m in meshes {
        let tris = m.indices.len() / 3;
        let l = m.name.to_ascii_lowercase();
        if l.contains("face")
            || l.contains("head")
            || l.contains("eye")
            || m.name.contains('颜')
            || m.name.contains('顔')
            || m.name.contains('目')
        {
            face_eyes += tris;
        } else if l.contains("hair") || m.name.contains('髪') || m.name.contains('发') {
            hair += tris;
        } else if l.contains("cloth")
            || l.contains("dress")
            || l.contains("skirt")
            || l.contains("coat")
            || m.name.contains('衣')
        {
            cloth += tris;
        } else {
            body_other += tris;
        }
    }

    let total = face_eyes + hair + cloth + body_other;
    let pct = |n: usize| {
        if total == 0 {
            0.0
        } else {
            ((n as f32 / total as f32) * 1000.0).round() / 10.0
        }
    };

    let zones = vec![
        ZoneBudget { zone: "face_eyes".into(), triangles: face_eyes, share_percent: pct(face_eyes) },
        ZoneBudget { zone: "hair".into(), triangles: hair, share_percent: pct(hair) },
        ZoneBudget { zone: "cloth_outfit".into(), triangles: cloth, share_percent: pct(cloth) },
        ZoneBudget { zone: "body_other".into(), triangles: body_other, share_percent: pct(body_other) },
    ];

    let mut recs = Vec::new();
    if total > 120_000 {
        recs.push(format!("Total triangles ({total}) exceed HoYoverse 120k target — decimate non-focal cloth or run hidden-skin culling."));
    }
    if hair > 50_000 {
        recs.push(format!("Hair triangles ({hair}) exceed 50k per-part budget — use 2.5D hair cards or tapered 4-sided strands."));
    }
    if total > 0 && pct(body_other) > 45.0 {
        recs.push("Body/skin accounts for >45% of triangles — run hidden-skin culling under opaque outfits.".into());
    }

    FocalBudgetReport {
        total_triangles: total,
        genshin_budget_ok: total <= 120_000 && hair <= 50_000,
        zones,
        recommendations: recs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_skin_culler_removes_occluded_triangles() {
        let mut skin = Mesh::uv_sphere(0.28, 12, 8);
        skin.name = "Body_Skin".into();
        let mut cloth = Mesh::uv_sphere(0.30, 12, 8);
        cloth.name = "Dress_Outer".into();

        let (culled_mesh, report) = cull_hidden_skin_triangles(&skin, &[&cloth], 0.05);
        assert!(report.culled_triangles > 0);
        assert_eq!(culled_mesh.indices.len() / 3, report.remaining_triangles);
        assert!(report.savings_percent > 50.0);
    }

    #[test]
    fn focal_poly_budget_categorizes_zones() {
        let mut face = Mesh::uv_sphere(0.1, 8, 6);
        face.name = "Face_Head".into();
        let mut hair = Mesh::uv_sphere(0.12, 8, 6);
        hair.name = "Hair_Long".into();
        let report = analyze_focal_poly_budget(&[face, hair]);
        assert!(report.genshin_budget_ok);
        assert!(report.total_triangles > 0);
        assert_eq!(report.zones.len(), 4);
    }
}
