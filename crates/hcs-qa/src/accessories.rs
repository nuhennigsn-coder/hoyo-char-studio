use glam::{Mat3, Vec2, Vec3};
use hcs_core::{Mesh, Vertex};

use crate::TriBvh;

/// Snaps a local-space accessory mesh (authored around origin with +Z pointing outward)
/// directly onto the closest surface point of `target_bvh` near `anchor_hint`,
/// oriented along the surface normal with `clearance_m` offset (zero floating, zero clipping).
pub fn snap_mesh_to_surface(
    accessory: &Mesh,
    target_bvh: &TriBvh,
    anchor_hint: Vec3,
    clearance_m: f32,
) -> Mesh {
    let mut out = accessory.clone();
    let Some((cp, raw_n, _)) = target_bvh.closest_point(anchor_hint, 2.0) else {
        return out;
    };
    let mut n = raw_n.normalize_or_zero();
    if n.length_squared() < 1e-6 {
        n = Vec3::Z;
    }
    // Ensure normal points toward the anchor_hint side
    if (anchor_hint - cp).dot(n) < 0.0 {
        n = -n;
    }
    let ref_up = if n.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let right = ref_up.cross(n).normalize_or_zero();
    let up = n.cross(right).normalize_or_zero();
    let rot = Mat3::from_cols(right, up, n);
    let origin = cp + n * clearance_m;

    for v in &mut out.vertices {
        let lp = Vec3::from_array(v.position);
        let ln = Vec3::from_array(v.normal);
        v.position = (origin + rot * lp).to_array();
        v.normal = (rot * ln).normalize_or_zero().to_array();
    }
    out.compute_smooth_normals();
    out
}

/// Generates a beveled Genshin/Endfield metallic button (`Metal_Button` -> auto-routes to `MatcapMetal`).
pub fn generate_button_metal(radius_m: f32) -> Mesh {
    let mut m = Mesh::uv_sphere(radius_m.max(0.003), 12, 8);
    m.name = "Metal_Button".to_string();
    // Flatten along +Z into a domed button sitting at z >= 0
    for v in &mut m.vertices {
        v.position[2] = (v.position[2] * 0.35) + radius_m * 0.35;
    }
    m.compute_smooth_normals();
    m
}

/// Generates a faceted Genshin Vision / crystal brooch (`Gem_Vision_Brooch` -> auto-routes to `GemVision`).
pub fn generate_vision_brooch(radius_m: f32) -> Mesh {
    let mut m = Mesh::uv_sphere(radius_m.max(0.008), 8, 6);
    m.name = "Gem_Vision_Brooch".to_string();
    for v in &mut m.vertices {
        v.position[2] = (v.position[2] * 0.45) + radius_m * 0.45;
    }
    m.compute_smooth_normals();
    m
}

/// Generates a stylized 2-loop + 2-tail Genshin baroque back bow (`Cloth_Back_Bow`).
pub fn generate_baroque_bow(width_m: f32) -> Mesh {
    let w = width_m.max(0.04);
    let h = w * 0.45;
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    // Left & right ribbon loops
    for &side in &[-1.0_f32, 1.0_f32] {
        let base = verts.len() as u32;
        let pts = [
            Vec3::new(0.0, 0.0, 0.004),
            Vec3::new(side * w * 0.5, h * 0.5, 0.015),
            Vec3::new(side * w * 0.5, -h * 0.5, 0.015),
            Vec3::new(side * w * 0.28, 0.0, 0.022),
        ];
        for (i, p) in pts.iter().enumerate() {
            verts.push(Vertex::new(*p, Vec3::Z, Vec2::new(i as f32 * 0.33, 0.5)));
        }
        indices.extend_from_slice(&[base, base + 1, base + 3, base, base + 3, base + 2]);
    }
    // Two hanging ribbon tails
    for &side in &[-1.0_f32, 1.0_f32] {
        let base = verts.len() as u32;
        let pts = [
            Vec3::new(side * w * 0.06, -h * 0.1, 0.006),
            Vec3::new(side * w * 0.18, -h * 0.1, 0.006),
            Vec3::new(side * w * 0.32, -h * 1.4, 0.010),
            Vec3::new(side * w * 0.14, -h * 1.4, 0.010),
        ];
        for (i, p) in pts.iter().enumerate() {
            verts.push(Vertex::new(*p, Vec3::Z, Vec2::new((i % 2) as f32, (i / 2) as f32)));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    let mut mesh = Mesh::new("Cloth_Back_Bow", verts, indices);
    mesh.compute_smooth_normals();
    mesh
}

/// Generates a hanging metallic catenary chain (`Metal_Chain` -> auto-routes to `MatcapMetal`)
/// between `start` and `end` with natural gravity sag `sag_m`.
pub fn generate_catenary_chain(start: Vec3, end: Vec3, sag_m: f32, links: usize) -> Mesh {
    let n = links.max(4);
    let link_r = ((end - start).length() / (n as f32 * 2.2)).clamp(0.002, 0.012);
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    for i in 0..n {
        let t = (i as f32 + 0.5) / n as f32;
        let sag = 4.0 * t * (1.0 - t) * sag_m;
        let center = start.lerp(end, t) - Vec3::new(0.0, sag, 0.0);
        let link = Mesh::uv_sphere(link_r, 8, 6);
        let base = verts.len() as u32;
        for mut v in link.vertices {
            v.position[0] += center.x;
            v.position[1] += center.y;
            v.position[2] += center.z;
            verts.push(v);
        }
        for idx in link.indices {
            indices.push(base + idx);
        }
    }

    let mut mesh = Mesh::new("Metal_Chain", verts, indices);
    mesh.compute_smooth_normals();
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bvh_snap_places_button_flush_on_cloth_surface() {
        let cloth = Mesh::uv_sphere(0.30, 16, 12);
        let bvh = TriBvh::build(&cloth);
        let button = generate_button_metal(0.01);
        let snapped = snap_mesh_to_surface(&button, &bvh, Vec3::new(0.0, 0.0, 0.50), 0.002);
        let (_, max_p) = snapped.bounds();
        assert!(max_p.z > 0.29 && max_p.z < 0.35);
    }

    #[test]
    fn baroque_bow_and_catenary_chain_build_valid_geometry() {
        let bow = generate_baroque_bow(0.18);
        assert_eq!(bow.name, "Cloth_Back_Bow");
        assert!(!bow.indices.is_empty());

        let chain = generate_catenary_chain(
            Vec3::new(-0.12, 1.0, 0.12),
            Vec3::new(0.12, 1.0, 0.12),
            0.06,
            10,
        );
        assert_eq!(chain.name, "Metal_Chain");
        let (min_p, _) = chain.bounds();
        assert!(min_p.y < 0.96, "Catenary chain should sag downward");
    }
}
