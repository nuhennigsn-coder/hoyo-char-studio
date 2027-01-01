use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3, Vec4};
use std::collections::HashMap;

/// GPU-ready vertex layout tailored for HoYoverse/Genshin NPR rendering.
/// Includes `smooth_normal` so Inverted Hull outlines extrude cleanly without cracking
/// along UV or hard-edge seams, and `color` (RGB = vertex tint/AO, A = outline thickness mask).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub smooth_normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

impl Vertex {
    pub fn new(position: Vec3, normal: Vec3, uv: Vec2) -> Self {
        let n = normal.normalize_or_zero();
        Self {
            position: position.to_array(),
            normal: n.to_array(),
            smooth_normal: n.to_array(),
            uv: uv.to_array(),
            color: [1.0, 1.0, 1.0, 1.0],
        }
    }
}

#[derive(Clone, Debug)]
pub struct Mesh {
    pub name: String,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl Mesh {
    pub fn new(name: impl Into<String>, vertices: Vec<Vertex>, indices: Vec<u32>) -> Self {
        let mut mesh = Self {
            name: name.into(),
            vertices,
            indices,
        };
        mesh.compute_smooth_normals();
        mesh
    }

    /// Computes position-welded smooth normals for crack-free Inverted Hull outlines.
    pub fn compute_smooth_normals(&mut self) {
        let mut accum: HashMap<[i32; 3], Vec3> = HashMap::with_capacity(self.vertices.len());

        for v in &self.vertices {
            let key = quantize_pos(v.position);
            let n = Vec3::from_array(v.normal);
            *accum.entry(key).or_insert(Vec3::ZERO) += n;
        }

        for v in &mut self.vertices {
            let key = quantize_pos(v.position);
            if let Some(sum) = accum.get(&key) {
                let smooth = sum.normalize_or_zero();
                if smooth.length_squared() > 0.0 {
                    v.smooth_normal = smooth.to_array();
                }
            }
        }
    }

    /// Transfers spherical/radial normals outward from `center` (standard anime hair shading technique).
    pub fn apply_spherical_normal_transfer(&mut self, center: Vec3, blend: f32) {
        let t = blend.clamp(0.0, 1.0);
        for v in &mut self.vertices {
            let pos = Vec3::from_array(v.position);
            let radial = (pos - center).normalize_or_zero();
            let orig = Vec3::from_array(v.normal);
            let blended = orig.lerp(radial, t).normalize_or_zero();
            if blended.length_squared() > 0.0 {
                v.normal = blended.to_array();
            }
        }
    }

    /// Returns `(min, max)` axis-aligned bounding box.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        if self.vertices.is_empty() {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for v in &self.vertices {
            let p = Vec3::from_array(v.position);
            min = min.min(p);
            max = max.max(p);
        }
        (min, max)
    }

    /// Centers the mesh at the origin and scales its height to `target_height` (e.g. 1.68 m).
    pub fn normalize_height(&mut self, target_height: f32) {
        let (min, max) = self.bounds();
        let size = max - min;
        let height = size.y.max(1e-5);
        let scale = target_height / height;
        let center_xz = Vec3::new((min.x + max.x) * 0.5, min.y, (min.z + max.z) * 0.5);

        for v in &mut self.vertices {
            let p = (Vec3::from_array(v.position) - center_xz) * scale;
            v.position = p.to_array();
        }
    }

    /// Generates a clean UV sphere for testing NPR shaders when no external mesh is provided.
    pub fn uv_sphere(radius: f32, segments: u32, rings: u32) -> Self {
        let segments = segments.max(3);
        let rings = rings.max(2);
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        for y in 0..=rings {
            let v = y as f32 / rings as f32;
            let theta = v * std::f32::consts::PI;
            let sin_t = theta.sin();
            let cos_t = theta.cos();

            for x in 0..=segments {
                let u = x as f32 / segments as f32;
                let phi = u * std::f32::consts::TAU;
                let sin_p = phi.sin();
                let cos_p = phi.cos();

                let normal = Vec3::new(sin_t * cos_p, cos_t, sin_t * sin_p);
                let pos = normal * radius;
                let mut vert = Vertex::new(pos, normal, Vec2::new(u, v));
                vert.color = Vec4::ONE.to_array();
                vertices.push(vert);
            }
        }

        let stride = segments + 1;
        for y in 0..rings {
            for x in 0..segments {
                let i0 = y * stride + x;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;

                indices.push(i0);
                indices.push(i2);
                indices.push(i1);

                indices.push(i1);
                indices.push(i2);
                indices.push(i3);
            }
        }

        Self::new("uv_sphere", vertices, indices)
    }
}

#[inline]
fn quantize_pos(p: [f32; 3]) -> [i32; 3] {
    [
        (p[0] * 10_000.0).round() as i32,
        (p[1] * 10_000.0).round() as i32,
        (p[2] * 10_000.0).round() as i32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uv_sphere_builds_valid_geometry() {
        let mesh = Mesh::uv_sphere(0.5, 16, 12);
        assert!(!mesh.vertices.is_empty());
        assert_eq!(mesh.indices.len() % 3, 0);
        let (min, max) = mesh.bounds();
        assert!((max.y - min.y - 1.0).abs() < 1e-3);
    }

    #[test]
    fn normalize_height_matches_168m() {
        let mut mesh = Mesh::uv_sphere(0.5, 12, 8);
        mesh.normalize_height(1.68);
        let (min, max) = mesh.bounds();
        assert!((min.y).abs() < 1e-4);
        assert!((max.y - 1.68).abs() < 1e-3);
    }

    #[test]
    fn spherical_normal_transfer_points_outward() {
        let mut mesh = Mesh::uv_sphere(1.0, 8, 6);
        mesh.apply_spherical_normal_transfer(Vec3::ZERO, 1.0);
        for v in &mesh.vertices {
            let p = Vec3::from_array(v.position).normalize_or_zero();
            let n = Vec3::from_array(v.normal);
            assert!(p.dot(n) > 0.99);
        }
    }
}
