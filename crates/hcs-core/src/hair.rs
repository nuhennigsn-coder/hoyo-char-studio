use crate::{Mesh, Vertex};
use glam::{Vec2, Vec3};

/// Parameters for generating a Genshin/HoYoverse-style curved anime hair strand
/// with continuous UVs `[0..1]` and tapered tip.
#[derive(Clone, Debug)]
pub struct HairStrandSpec {
    pub name: String,
    /// Control points from scalp root to tip (at least 2 points).
    pub control_points: Vec<Vec3>,
    /// Number of subdivisions along the strand length.
    pub length_segments: usize,
    /// Half-width at the root in meters.
    pub root_width: f32,
    /// Ridge thickness (2.5D prism depth) at the root in meters.
    pub root_thickness: f32,
    /// Cranial sphere center for automatic anime spherical normal transfer.
    pub head_center: Vec3,
}

impl HairStrandSpec {
    /// Generates a clean 2.5D diamond-cross-section anime hair strand with continuous UVs,
    /// tapered root/tip, and spherical normal transfer for clean cel shading.
    pub fn build_mesh(&self) -> Mesh {
        let segs = self.length_segments.max(2);
        let pts = sample_polyline(&self.control_points, segs);
        let mut vertices = Vec::with_capacity((segs + 1) * 4);
        let mut indices = Vec::with_capacity(segs * 18);

        // Cross-section: 4 points per ring (left, front-ridge, right, back-ridge)
        for (i, &p) in pts.iter().enumerate() {
            let v_coord = i as f32 / segs as f32;
            let tangent = if i == 0 {
                (pts[1] - pts[0]).normalize_or_zero()
            } else if i + 1 == pts.len() {
                (pts[i] - pts[i - 1]).normalize_or_zero()
            } else {
                (pts[i + 1] - pts[i - 1]).normalize_or_zero()
            };

            let outward = (p - self.head_center).normalize_or_zero();
            let mut side = tangent.cross(outward).normalize_or_zero();
            if side.length_squared() < 1e-6 {
                side = Vec3::X;
            }
            let forward = side.cross(tangent).normalize_or_zero();

            // Smooth root-to-tip anime taper (fullest around v=0.25, sharp tip at v=1.0)
            let taper = ((1.0 - v_coord).powf(0.75) * (0.55 + 0.45 * (v_coord * std::f32::consts::PI).sin())).max(0.02);
            let w = self.root_width * taper;
            let th = self.root_thickness * taper;

            let ring_pos = [
                p - side * w,
                p + forward * th,
                p + side * w,
                p - forward * (th * 0.4),
            ];
            let ring_nrm = [-side, forward, side, -forward];
            let ring_u = [0.0, 0.35, 0.70, 1.0];

            for k in 0..4 {
                vertices.push(Vertex::new(
                    ring_pos[k],
                    ring_nrm[k],
                    Vec2::new(ring_u[k], v_coord),
                ));
            }
        }

        for i in 0..segs {
            let r0 = (i * 4) as u32;
            let r1 = ((i + 1) * 4) as u32;
            for k in 0..4u32 {
                let kn = (k + 1) % 4;
                let a = r0 + k;
                let b = r0 + kn;
                let c = r1 + k;
                let d = r1 + kn;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }

        let mut mesh = Mesh::new(self.name.clone(), vertices, indices);
        mesh.apply_spherical_normal_transfer(self.head_center, 0.85);
        mesh.compute_smooth_normals();
        mesh
    }
}

fn sample_polyline(ctrl: &[Vec3], segs: usize) -> Vec<Vec3> {
    if ctrl.len() < 2 {
        return vec![Vec3::ZERO; segs + 1];
    }
    let mut out = Vec::with_capacity(segs + 1);
    let max_idx = (ctrl.len() - 1) as f32;
    for i in 0..=segs {
        let t = (i as f32 / segs as f32) * max_idx;
        let idx = (t.floor() as usize).min(ctrl.len() - 2);
        let frac = t - idx as f32;
        out.push(ctrl[idx].lerp(ctrl[idx + 1], frac));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_valid_tapered_anime_hair_strand() {
        let spec = HairStrandSpec {
            name: "Hair_Bang_Center".into(),
            control_points: vec![
                Vec3::new(0.0, 1.66, 0.04),
                Vec3::new(0.0, 1.58, 0.11),
                Vec3::new(0.01, 1.46, 0.12),
            ],
            length_segments: 8,
            root_width: 0.028,
            root_thickness: 0.012,
            head_center: Vec3::new(0.0, 1.55, 0.0),
        };
        let mesh = spec.build_mesh();
        assert_eq!(mesh.vertices.len(), 9 * 4);
        assert_eq!(mesh.indices.len() % 3, 0);
        // UVs should span [0, 1] continuously along length
        assert!((mesh.vertices.first().unwrap().uv[1] - 0.0).abs() < 1e-5);
        assert!((mesh.vertices.last().unwrap().uv[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn generates_interlocking_three_strand_braid() {
        let braid = BraidSpec {
            name: "Hair_Braid_Back".into(),
            control_points: vec![
                Vec3::new(0.0, 1.55, -0.09),
                Vec3::new(0.0, 1.30, -0.11),
                Vec3::new(0.0, 1.05, -0.10),
            ],
            length_segments: 16,
            strand_radius: 0.012,
            braid_width: 0.022,
            twists: 4.0,
            head_center: Vec3::new(0.0, 1.55, 0.0),
        };
        let mesh = braid.build_mesh();
        assert_eq!(mesh.vertices.len(), 3 * 17 * 4);
        assert_eq!(mesh.indices.len() % 3, 0);
        assert!(!mesh.indices.is_empty());
    }
}

/// 2AM "Braid Tech": procedural low-poly 3-strand interlocking anime braid generator.
/// Each strand follows a figure-8 / helical wave along the spine with continuous UVs
/// so a single HoYoverse hair texture + Angel Ring shader wraps cleanly.
#[derive(Clone, Debug)]
pub struct BraidSpec {
    pub name: String,
    pub control_points: Vec<Vec3>,
    pub length_segments: usize,
    pub strand_radius: f32,
    pub braid_width: f32,
    pub twists: f32,
    pub head_center: Vec3,
}

impl BraidSpec {
    pub fn build_mesh(&self) -> Mesh {
        let segs = self.length_segments.max(6);
        let spine = sample_polyline(&self.control_points, segs);
        let mut vertices = Vec::with_capacity(3 * (segs + 1) * 4);
        let mut indices = Vec::with_capacity(3 * segs * 4 * 6);

        for strand_idx in 0..3 {
            let phase = (strand_idx as f32) * std::f32::consts::TAU / 3.0;
            let base_vert = vertices.len() as u32;

            for (i, &center) in spine.iter().enumerate() {
                let t = i as f32 / segs as f32;
                let tangent = if i == 0 {
                    (spine[1] - spine[0]).normalize_or_zero()
                } else if i == segs {
                    (spine[segs] - spine[segs - 1]).normalize_or_zero()
                } else {
                    (spine[i + 1] - spine[i - 1]).normalize_or_zero()
                };
                let ref_up = if tangent.y.abs() > 0.9 { Vec3::Z } else { Vec3::Y };
                let right = tangent.cross(ref_up).normalize_or_zero();
                let forward = right.cross(tangent).normalize_or_zero();

                let taper = (1.0 - t * 0.65).max(0.2);
                let angle = t * self.twists * std::f32::consts::TAU + phase;
                // Interlocking braid weave: sinusoidal X + double-frequency Z over/under
                let offset = right * (angle.sin() * self.braid_width * taper)
                    + forward * ((2.0 * angle).sin() * self.braid_width * 0.45 * taper);
                let p = center + offset;
                let r = self.strand_radius * taper;

                let profile = [
                    (right * r, right, 0.0_f32),
                    (forward * r, forward, 0.33_f32),
                    (-right * r, -right, 0.66_f32),
                    (-forward * r, -forward, 1.0_f32),
                ];
                for (po, n, u) in profile {
                    vertices.push(Vertex::new(p + po, n, glam::Vec2::new(u, t)));
                }
            }

            for i in 0..segs {
                let row0 = base_vert + (i * 4) as u32;
                let row1 = base_vert + ((i + 1) * 4) as u32;
                for k in 0..4u32 {
                    let k_next = (k + 1) % 4;
                    let a = row0 + k;
                    let b = row0 + k_next;
                    let c = row1 + k;
                    let d = row1 + k_next;
                    indices.extend_from_slice(&[a, c, b, b, c, d]);
                }
            }
        }

        let mut mesh = Mesh::new(self.name.clone(), vertices, indices);
        mesh.apply_spherical_normal_transfer(self.head_center, 0.65);
        mesh.compute_smooth_normals();
        mesh
    }
}

