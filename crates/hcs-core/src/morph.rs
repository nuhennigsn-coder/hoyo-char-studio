use crate::Mesh;
use glam::Vec3;

/// Sparse delta entry for a single vertex in a Shape Key (Morph Target).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MorphDelta {
    pub vertex_index: u32,
    pub delta_pos: [f32; 3],
}

/// Sparse Shape Key targeting a named mesh (e.g. `Shekaru_Head_Sacred`).
/// Compatible with Genshin/PMX facial morphs (blink, smile, vowels, ARKit 52).
#[derive(Clone, Debug, PartialEq)]
pub struct MorphTarget {
    pub mesh_name: String,
    pub name: String,
    pub weight: f32,
    pub deltas: Vec<MorphDelta>,
}

impl MorphTarget {
    pub fn new(mesh_name: impl Into<String>, name: impl Into<String>, deltas: Vec<MorphDelta>) -> Self {
        Self {
            mesh_name: mesh_name.into(),
            name: name.into(),
            weight: 0.0,
            deltas,
        }
    }
}

/// Evaluates a list of active `MorphTarget`s onto a rest-pose `Mesh`, returning
/// a deformed copy ready for GPU upload.
pub fn evaluate_morphs(rest: &Mesh, morphs: &[MorphTarget]) -> Mesh {
    let mut out = rest.clone();
    let mut touched = false;

    for m in morphs {
        if m.mesh_name != rest.name || m.weight.abs() < 1e-5 {
            continue;
        }
        touched = true;
        let w = m.weight;
        for d in &m.deltas {
            if let Some(v) = out.vertices.get_mut(d.vertex_index as usize) {
                v.position[0] += d.delta_pos[0] * w;
                v.position[1] += d.delta_pos[1] * w;
                v.position[2] += d.delta_pos[2] * w;
            }
        }
    }

    if touched {
        out.compute_smooth_normals();
    }
    out
}

/// Non-destructive 5×5×5 Free-Form Deformation (FFD) Lattice for Genshin Face/Body identity
/// sculpting without breaking sacred topology or Shape Keys.
#[derive(Clone, Debug)]
pub struct Lattice5x5x5 {
    pub min: Vec3,
    pub max: Vec3,
    /// 5 * 5 * 5 = 125 control-point offsets in world space (indexed `z * 25 + y * 5 + x`).
    pub offsets: Vec<Vec3>,
}

impl Lattice5x5x5 {
    pub fn from_mesh_bounds(mesh: &Mesh) -> Self {
        let (min, max) = mesh.bounds();
        Self {
            min,
            max,
            offsets: vec![Vec3::ZERO; 125],
        }
    }

    #[inline]
    pub fn idx(x: usize, y: usize, z: usize) -> usize {
        z * 25 + y * 5 + x
    }

    pub fn set_offset(&mut self, x: usize, y: usize, z: usize, offset: Vec3) {
        if x < 5 && y < 5 && z < 5 {
            self.offsets[Self::idx(x, y, z)] = offset;
        }
    }

    /// Evaluates the 4th-degree Bernstein FFD displacement at world position `p`.
    pub fn sample_displacement(&self, p: Vec3) -> Vec3 {
        let size = (self.max - self.min).max(Vec3::splat(1e-5));
        let uvw = ((p - self.min) / size).clamp(Vec3::ZERO, Vec3::ONE);
        let bx = bernstein4(uvw.x);
        let by = bernstein4(uvw.y);
        let bz = bernstein4(uvw.z);

        let mut disp = Vec3::ZERO;
        for z in 0..5 {
            let wz = bz[z];
            for y in 0..5 {
                let wyz = by[y] * wz;
                for x in 0..5 {
                    let w = bx[x] * wyz;
                    disp += self.offsets[Self::idx(x, y, z)] * w;
                }
            }
        }
        disp
    }

    /// Applies the 5×5×5 lattice displacement to a mesh in place.
    pub fn apply_to_mesh(&self, mesh: &mut Mesh) {
        for v in &mut mesh.vertices {
            let p = Vec3::from_array(v.position);
            let displaced = p + self.sample_displacement(p);
            v.position = displaced.to_array();
        }
        mesh.compute_smooth_normals();
    }
}

#[inline]
fn bernstein4(t: f32) -> [f32; 5] {
    let u = 1.0 - t;
    let u2 = u * u;
    let t2 = t * t;
    [
        u2 * u2,
        4.0 * t * u2 * u,
        6.0 * t2 * u2,
        4.0 * t2 * t * u,
        t2 * t2,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_key_deforms_target_vertices_linearly() {
        let mesh = Mesh::uv_sphere(0.5, 8, 6);
        let orig_y = mesh.vertices[0].position[1];
        let mut morph = MorphTarget::new(
            "uv_sphere",
            "Blink_L",
            vec![MorphDelta {
                vertex_index: 0,
                delta_pos: [0.0, -0.02, 0.0],
            }],
        );
        morph.weight = 0.5;
        let deformed = evaluate_morphs(&mesh, &[morph]);
        assert!((deformed.vertices[0].position[1] - (orig_y - 0.01)).abs() < 1e-6);
    }

    #[test]
    fn lattice_5x5x5_uniform_translation_moves_mesh_exactly() {
        let mut mesh = Mesh::uv_sphere(0.5, 8, 6);
        let orig_pos = Vec3::from_array(mesh.vertices[0].position);
        let mut lat = Lattice5x5x5::from_mesh_bounds(&mesh);
        let shift = Vec3::new(0.02, -0.01, 0.03);
        for o in &mut lat.offsets {
            *o = shift;
        }
        lat.apply_to_mesh(&mut mesh);
        let new_pos = Vec3::from_array(mesh.vertices[0].position);
        assert!((new_pos - (orig_pos + shift)).length() < 1e-5);
    }
}
