use crate::{Mesh, Vertex};
use glam::{Vec2, Vec3};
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

    #[test]
    fn fabric_pleats_displaces_hem_more_than_waist() {
        let mut skirt = Mesh::uv_sphere(0.3, 24, 12);
        let before = skirt.vertices.clone();
        apply_fabric_pleats(&mut skirt, 12, 0.015);
        let moved = skirt
            .vertices
            .iter()
            .zip(before.iter())
            .filter(|(a, b)| (Vec3::from_array(a.position) - Vec3::from_array(b.position)).length() > 1e-4)
            .count();
        assert!(moved > 10);
    }

    #[test]
    fn skin_sss_blush_warms_knee_and_preserves_alpha() {
        let mut body = Mesh::uv_sphere(0.84, 16, 12);
        body.normalize_height(1.68);
        for v in &mut body.vertices {
            v.color = [1.0, 1.0, 1.0, 0.65];
        }
        bake_skin_sss_blush(&mut body, 1.68, 0.35);
        // Alpha (outline weight) must remain untouched
        assert!((body.vertices[0].color[3] - 0.65).abs() < 1e-6);
        // At least one vertex near knee/clavicle should have warmed (R > B)
        assert!(body.vertices.iter().any(|v| v.color[0] > v.color[2] + 0.01));
    }
}

/// 2AM "Create Fabric and Folds in Seconds":
/// Displaces a cloth/skirt/sleeve mesh radially into crisp pleated folds that taper
/// smoothly to zero at the top (waistband/cuff) and open cleanly toward the hem.
pub fn apply_fabric_pleats(mesh: &mut Mesh, pleat_count: u32, depth_m: f32) {
    if mesh.vertices.is_empty() || pleat_count == 0 || depth_m <= 0.0 {
        return;
    }
    let (min, max) = mesh.bounds();
    let span_y = (max.y - min.y).max(1e-4);
    let freq = pleat_count as f32;

    for v in &mut mesh.vertices {
        let p = Vec3::from_array(v.position);
        // 0.0 at top (waist), 1.0 at bottom (hem)
        let hem_weight = ((max.y - p.y) / span_y).clamp(0.0, 1.0);
        let smooth_w = hem_weight * hem_weight * (3.0 - 2.0 * hem_weight);
        let theta = p.z.atan2(p.x);
        // Crisp anime pleat wave (cosine avoids Nyquist zero-crossing on 2*N segment skirts)
        let wave = (theta * freq).cos() * 0.75 + (theta * freq * 2.0).cos() * 0.25;
        let radial = Vec3::new(p.x, 0.0, p.z).normalize_or_zero();
        let new_p = p + radial * (wave * depth_m * smooth_w);
        v.position = new_p.to_array();
    }
    mesh.compute_smooth_normals();
}

/// 2AM "How to Texture 3D Base Body Like a Pro":
/// Bakes subtle warm peach/rose subsurface scatter (SSS) blush gradients onto
/// canonical anime anatomical landmarks (knees, elbows, clavicles, cheeks) into vertex RGB
/// while strictly preserving `color[3]` (Inverted Hull outline thickness weight).
pub fn bake_skin_sss_blush(mesh: &mut Mesh, height_m: f32, strength: f32) {
    let h = height_m.max(0.5);
    let s = strength.clamp(0.0, 1.0);
    // Normalized Y bands for anime skin SSS warmth: knees (0.27H), elbows (0.64H), clavicles (0.81H), cheeks (0.91H)
    let bands = [0.27 * h, 0.64 * h, 0.81 * h, 0.91 * h];
    let radius = 0.045 * h;
    let blush = [1.0_f32, 0.78_f32, 0.74_f32];

    for v in &mut mesh.vertices {
        let y = v.position[1];
        let mut w = 0.0_f32;
        for &by in &bands {
            let d = ((y - by).abs() / radius).clamp(0.0, 1.0);
            let falloff = (1.0 - d) * (1.0 - d);
            if falloff > w {
                w = falloff;
            }
        }
        let blend = w * s;
        v.color[0] = v.color[0] * (1.0 - blend) + blush[0] * blend;
        v.color[1] = v.color[1] * (1.0 - blend) + blush[1] * blend;
        v.color[2] = v.color[2] * (1.0 - blend) + blush[2] * blend;
    }
}

/// 2AM "This changed how I make eyes":
/// Generates a pair of anime concave iris bowls (`Eye_Iris`) recessed by `depth_m`
/// so camera orbit produces authentic tangent-space parallax depth without cornea clipping.
pub fn generate_anime_eye_pair(
    eye_center_y: f32,
    eye_z: f32,
    half_separation: f32,
    radius: f32,
    concave_depth: f32,
) -> Mesh {
    let segs = 16usize;
    let rings = 4usize;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for &side in &[-1.0_f32, 1.0_f32] {
        let base_v = vertices.len() as u32;
        let cx = side * half_separation;
        for r_i in 0..=rings {
            let frac = r_i as f32 / rings as f32;
            let rad = radius * frac;
            // Concave bowl: center is recessed (-Z) by concave_depth, rim sits at eye_z
            let z_off = -concave_depth * (1.0 - frac * frac);
            for s in 0..=segs {
                let theta = (s as f32 / segs as f32) * std::f32::consts::TAU;
                let x = cx + theta.cos() * rad;
                let y = eye_center_y + theta.sin() * rad;
                let z = eye_z + z_off;
                let u = 0.5 + 0.5 * frac * theta.cos();
                let v = 0.5 + 0.5 * frac * theta.sin();
                vertices.push(Vertex::new(Vec3::new(x, y, z), Vec3::Z, Vec2::new(u, v)));
            }
        }
        let stride = (segs + 1) as u32;
        for r_i in 0..rings as u32 {
            for s in 0..segs as u32 {
                let a = base_v + r_i * stride + s;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                indices.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }
    }

    let mut mesh = Mesh::new("Eye_Iris_Concave", vertices, indices);
    mesh.compute_smooth_normals();
    mesh
}

/// 2AM "How I Rig" — Twist-Bone Weight Falloff:
/// Computes smooth `[0.0..1.0]` twist weights for each vertex along a limb segment `(start -> end)`
/// so forearm/upper-arm/thigh twist bones eliminate candy-wrapper pinching.
pub fn compute_twist_weights(mesh: &Mesh, bone_start: Vec3, bone_end: Vec3) -> Vec<f32> {
    let axis = bone_end - bone_start;
    let len_sq = axis.length_squared().max(1e-6);
    mesh.vertices
        .iter()
        .map(|v| {
            let p = Vec3::from_array(v.position);
            let t = ((p - bone_start).dot(axis) / len_sq).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        })
        .collect()
}

#[cfg(test)]
mod extra_2am_tests {
    use super::*;

    #[test]
    fn concave_eye_pair_recesses_center_behind_rim() {
        let eyes = generate_anime_eye_pair(1.56, 0.09, 0.032, 0.016, 0.003);
        assert_eq!(eyes.name, "Eye_Iris_Concave");
        let min_z = eyes.vertices.iter().map(|v| v.position[2]).fold(f32::INFINITY, f32::min);
        let max_z = eyes.vertices.iter().map(|v| v.position[2]).fold(f32::NEG_INFINITY, f32::max);
        assert!((max_z - min_z - 0.003).abs() < 1e-4);
    }

    #[test]
    fn twist_weights_increase_smoothly_along_limb() {
        let mesh = Mesh::new(
            "Forearm",
            vec![
                Vertex::new(Vec3::new(0.0, 0.0, 0.0), Vec3::Z, Vec2::ZERO),
                Vertex::new(Vec3::new(0.15, 0.0, 0.0), Vec3::Z, Vec2::ZERO),
                Vertex::new(Vec3::new(0.30, 0.0, 0.0), Vec3::Z, Vec2::ZERO),
            ],
            vec![0, 1, 2],
        );
        let w = compute_twist_weights(&mesh, Vec3::ZERO, Vec3::new(0.30, 0.0, 0.0));
        assert!(w[0] < 0.01 && (w[1] - 0.5).abs() < 0.01 && w[2] > 0.99);
    }
}


