use crate::{Mesh, Vertex};
use glam::Vec3;
use std::collections::HashMap;

/// Mirrors a mesh across the X=0 symmetry plane, flipping triangle winding and
/// welding center-seam normals (`|x| < 1mm -> nx = 0`) so cel-shading never shows
/// a hard seam down the middle of the face, hair, or outfit.
pub fn mirror_x(mesh: &Mesh, new_name: impl Into<String>) -> Mesh {
    let mut vertices = Vec::with_capacity(mesh.vertices.len() * 2);
    let mut indices = Vec::with_capacity(mesh.indices.len() * 2);

    // Original side (clamp near-center normal.x to 0 for seamless cel shading)
    for &v in &mesh.vertices {
        let mut lv = v;
        if lv.position[0].abs() < 0.001 {
            lv.normal[0] = 0.0;
            let n = Vec3::from_array(lv.normal).normalize_or_zero();
            if n.length_squared() > 0.0 {
                lv.normal = n.to_array();
            }
        }
        vertices.push(lv);
    }
    indices.extend_from_slice(&mesh.indices);

    // Mirrored side (negate X, flip winding)
    let base = mesh.vertices.len() as u32;
    for &v in &mesh.vertices {
        let mut rv = v;
        rv.position[0] = -rv.position[0];
        rv.normal[0] = if rv.position[0].abs() < 0.001 {
            0.0
        } else {
            -rv.normal[0]
        };
        rv.smooth_normal[0] = -rv.smooth_normal[0];
        let n = Vec3::from_array(rv.normal).normalize_or_zero();
        if n.length_squared() > 0.0 {
            rv.normal = n.to_array();
        }
        vertices.push(rv);
    }

    for tri in mesh.indices.chunks_exact(3) {
        indices.push(base + tri[0]);
        indices.push(base + tri[2]);
        indices.push(base + tri[1]);
    }

    Mesh::new(new_name, vertices, indices)
}

/// Pro anime timelapse trick: extracts a clean clothing/stocking/sleeve shell directly
/// from a normalized height band (`y_min_ratio..y_max_ratio` in `[0, 1]`) of a body mesh
/// and pushes it outward along `smooth_normal` by `offset_m` (e.g. `0.004` = 4 mm) for
/// zero-clipping layered outfits.
pub fn extract_cloth_shell(
    body: &Mesh,
    name: impl Into<String>,
    y_min_ratio: f32,
    y_max_ratio: f32,
    offset_m: f32,
) -> Mesh {
    let (bmin, bmax) = body.bounds();
    let h = (bmax.y - bmin.y).max(1e-5);
    let y_lo = bmin.y + h * y_min_ratio.clamp(0.0, 1.0);
    let y_hi = bmin.y + h * y_max_ratio.clamp(0.0, 1.0);

    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    for tri in body.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
        let (Some(v0), Some(v1), Some(v2)) = (
            body.vertices.get(i0 as usize),
            body.vertices.get(i1 as usize),
            body.vertices.get(i2 as usize),
        ) else {
            continue;
        };
        let cy = (v0.position[1] + v1.position[1] + v2.position[1]) / 3.0;
        if cy < y_lo || cy > y_hi {
            continue;
        }
        for &old_i in &[i0, i1, i2] {
            let new_i = *remap.entry(old_i).or_insert_with(|| {
                let mut v = body.vertices[old_i as usize];
                let p = Vec3::from_array(v.position);
                let sn = Vec3::from_array(v.smooth_normal).normalize_or_zero();
                v.position = (p + sn * offset_m).to_array();
                let id = vertices.len() as u32;
                vertices.push(v);
                id
            });
            indices.push(new_i);
        }
    }

    Mesh::new(name, vertices, indices)
}

/// Bakes subtle anime vertical/hem ambient occlusion into `Vertex::color.rgb`
/// (preserving `color.a` outline thickness mask) so cel-shading has rich depth
/// instead of looking flat plastic.
pub fn bake_vertical_ao(mesh: &mut Mesh, bottom_factor: f32, top_factor: f32) {
    let (bmin, bmax) = mesh.bounds();
    let h = (bmax.y - bmin.y).max(1e-5);
    let bf = bottom_factor.clamp(0.4, 1.0);
    let tf = top_factor.clamp(0.4, 1.0);

    for v in &mut mesh.vertices {
        let t = ((v.position[1] - bmin.y) / h).clamp(0.0, 1.0);
        let ao = bf + (tf - bf) * t;
        v.color[0] *= ao;
        v.color[1] *= ao;
        v.color[2] *= ao;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;

    #[test]
    fn mirror_x_doubles_geometry_and_welds_center_normals() {
        let half = Mesh::new(
            "Half",
            vec![
                Vertex::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.866), Vec2::ZERO),
                Vertex::new(Vec3::new(0.2, 0.0, 0.0), Vec3::Z, Vec2::X),
                Vertex::new(Vec3::new(0.0, 0.2, 0.0), Vec3::new(0.5, 0.0, 0.866), Vec2::Y),
            ],
            vec![0, 1, 2],
        );
        let full = mirror_x(&half, "Full");
        assert_eq!(full.vertices.len(), 6);
        assert_eq!(full.indices.len(), 6);
        // Center-seam vertex normal.x must be 0.0
        assert!(full.vertices[0].normal[0].abs() < 1e-6);
    }

    #[test]
    fn extract_cloth_shell_offsets_band_outward() {
        let mut body = Mesh::uv_sphere(0.5, 16, 12);
        body.normalize_height(1.68);
        let skirt = extract_cloth_shell(&body, "Skirt_Shell", 0.35, 0.65, 0.005);
        assert!(!skirt.vertices.is_empty());
        assert!(skirt.vertices.len() < body.vertices.len());
    }

    #[test]
    fn bake_vertical_ao_preserves_outline_alpha() {
        let mut mesh = Mesh::uv_sphere(0.5, 8, 6);
        mesh.vertices[0].color = [1.0, 1.0, 1.0, 0.75];
        bake_vertical_ao(&mut mesh, 0.80, 1.0);
        assert!((mesh.vertices[0].color[3] - 0.75).abs() < 1e-6);
    }
}
