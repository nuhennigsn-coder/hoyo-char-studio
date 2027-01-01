use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Collision primitive used to keep anime hair, skirts, and ribbons from clipping into the body.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Collider {
    Sphere {
        center: Vec3,
        radius: f32,
    },
    Capsule {
        a: Vec3,
        b: Vec3,
        radius: f32,
    },
}

impl Collider {
    /// Pushes a point `p` with `point_radius` outside the collider if penetrating.
    pub fn resolve(&self, p: Vec3, point_radius: f32) -> Vec3 {
        match *self {
            Collider::Sphere { center, radius } => {
                let min_d = radius + point_radius;
                let diff = p - center;
                let d2 = diff.length_squared();
                if d2 < min_d * min_d {
                    let dir = if d2 > 1e-10 {
                        diff / d2.sqrt()
                    } else {
                        Vec3::Y
                    };
                    center + dir * min_d
                } else {
                    p
                }
            }
            Collider::Capsule { a, b, radius } => {
                let ab = b - a;
                let t = if ab.length_squared() > 1e-10 {
                    (p - a).dot(ab) / ab.length_squared()
                } else {
                    0.0
                }
                .clamp(0.0, 1.0);
                let closest = a + ab * t;
                let min_d = radius + point_radius;
                let diff = p - closest;
                let d2 = diff.length_squared();
                if d2 < min_d * min_d {
                    let dir = if d2 > 1e-10 {
                        diff / d2.sqrt()
                    } else {
                        Vec3::Y
                    };
                    closest + dir * min_d
                } else {
                    p
                }
            }
        }
    }
}

/// A single Verlet-integrated joint in a SpringBone chain (VRM 1.0 / HoYoverse style).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpringJoint {
    pub name: String,
    pub position: Vec3,
    pub prev_position: Vec3,
    pub rest_dir: Vec3,
    pub length: f32,
    pub hit_radius: f32,
}

/// Calibrated SpringBone chain for Genshin/HoYoverse secondary motion (hair, skirts, ribbons).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpringChain {
    pub name: String,
    pub root_position: Vec3,
    pub stiffness: f32,
    pub drag: f32,
    pub gravity_power: f32,
    pub gravity_dir: Vec3,
    pub joints: Vec<SpringJoint>,
}

impl SpringChain {
    /// HoYoverse-calibrated hair strand preset (crisp bounce, low jitter).
    pub fn hair_preset(name: impl Into<String>, root: Vec3, segments: usize, seg_len: f32) -> Self {
        Self::new_vertical(name, root, segments, seg_len, 0.28, 0.35, 0.45, 0.015)
    }

    /// HoYoverse-calibrated pleated skirt preset (higher stiffness, larger collider radius).
    pub fn skirt_preset(name: impl Into<String>, root: Vec3, segments: usize, seg_len: f32) -> Self {
        Self::new_vertical(name, root, segments, seg_len, 0.42, 0.40, 0.65, 0.025)
    }

    fn new_vertical(
        name: impl Into<String>,
        root: Vec3,
        segments: usize,
        seg_len: f32,
        stiffness: f32,
        drag: f32,
        gravity_power: f32,
        hit_radius: f32,
    ) -> Self {
        let mut joints = Vec::with_capacity(segments);
        for i in 0..segments {
            let p = root + Vec3::NEG_Y * (seg_len * (i + 1) as f32);
            joints.push(SpringJoint {
                name: format!("joint_{i}"),
                position: p,
                prev_position: p,
                rest_dir: Vec3::NEG_Y,
                length: seg_len,
                hit_radius,
            });
        }
        Self {
            name: name.into(),
            root_position: root,
            stiffness,
            drag,
            gravity_power,
            gravity_dir: Vec3::NEG_Y,
            joints,
        }
    }

    /// Advances the SpringBone chain by `dt` seconds with optional `wind` force and `colliders`.
    pub fn step(&mut self, dt: f32, wind: Vec3, colliders: &[Collider]) {
        let dt = dt.clamp(1.0 / 240.0, 1.0 / 20.0);
        let mut parent_pos = self.root_position;

        for joint in &mut self.joints {
            let vel = (joint.position - joint.prev_position) * (1.0 - self.drag.clamp(0.0, 0.99));
            let rest_target = parent_pos + joint.rest_dir.normalize_or_zero() * joint.length;
            let stiffness_force = (rest_target - joint.position) * self.stiffness;
            let ext_force = (self.gravity_dir * self.gravity_power + wind) * (dt * dt);

            let mut next = joint.position + vel + stiffness_force * dt + ext_force;

            // Enforce bone length + collider clearance (2 iterations for convergence)
            for _ in 0..2 {
                let dir = (next - parent_pos).normalize_or_zero();
                next = parent_pos + dir * joint.length;
                for col in colliders {
                    next = col.resolve(next, joint.hit_radius);
                }
            }
            let dir_post = (next - parent_pos).normalize_or_zero();
            next = parent_pos + dir_post * joint.length;
            for col in colliders {
                next = col.resolve(next, joint.hit_radius);
            }

            joint.prev_position = joint.position;
            joint.position = next;
            parent_pos = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spring_chain_preserves_bone_lengths_under_wind() {
        let mut chain = SpringChain::hair_preset("Ponytail", Vec3::new(0.0, 1.5, 0.0), 4, 0.12);
        for _ in 0..30 {
            chain.step(1.0 / 60.0, Vec3::new(2.5, 0.0, 0.0), &[]);
        }
        let mut parent = chain.root_position;
        for j in &chain.joints {
            let len = (j.position - parent).length();
            assert!((len - j.length).abs() < 1e-4);
            parent = j.position;
        }
        // Wind in +X should sway the tip toward +X
        assert!(chain.joints.last().unwrap().position.x > 0.0);
    }

    #[test]
    fn skirt_collider_prevents_penetration() {
        let mut skirt = SpringChain::skirt_preset("SkirtFront", Vec3::new(0.0, 0.9, 0.05), 3, 0.15);
        let thigh = Collider::Sphere {
            center: Vec3::new(0.0, 0.6, 0.05),
            radius: 0.12,
        };
        for _ in 0..20 {
            skirt.step(1.0 / 60.0, Vec3::ZERO, &[thigh]);
        }
        for j in &skirt.joints {
            let dist = (j.position - Vec3::new(0.0, 0.6, 0.05)).length();
            assert!(dist >= 0.12 + j.hit_radius - 1e-3);
        }
    }

    #[test]
    fn four_bone_jiggle_cluster_clamps_and_damps() {
        let mut cluster = FourBoneJiggleCluster::bust_preset("Bust_L", Vec3::new(0.08, 1.25, 0.10));
        // Strong sudden upward impulse
        cluster.step(1.0 / 60.0, Vec3::new(0.0, 50.0, 0.0));
        for bone in &cluster.bones {
            assert!(bone.offset.length() <= bone.max_displacement + 1e-4);
        }
        // Damping should settle toward zero over time
        let peak = cluster.bones[1].offset.length();
        for _ in 0..120 {
            cluster.step(1.0 / 60.0, Vec3::ZERO);
        }
        assert!(cluster.bones[1].offset.length() < peak * 0.25);
    }
}

/// 2AM "4 Bones, trust me" AAA gacha jiggle physics setup:
/// 4 coupled spring bones (Root -> Primary -> Secondary -> Tip) with anisotropic stiffness
/// and hard displacement clamping so bust, hair clusters, and ribbons never explode or clip.
#[derive(Clone, Debug)]
pub struct JiggleBone {
    pub role: &'static str,
    pub rest_position: Vec3,
    pub offset: Vec3,
    pub velocity: Vec3,
    pub stiffness: Vec3,
    pub damping: f32,
    pub max_displacement: f32,
}

#[derive(Clone, Debug)]
pub struct FourBoneJiggleCluster {
    pub name: String,
    pub bones: [JiggleBone; 4],
    pub coupling: f32,
}

impl FourBoneJiggleCluster {
    /// Calibrated HoYoverse / WuWa 4-bone bust jiggle preset (real-scale meters).
    pub fn bust_preset(name: impl Into<String>, anchor: Vec3) -> Self {
        Self {
            name: name.into(),
            coupling: 0.35,
            bones: [
                JiggleBone {
                    role: "root_anchor",
                    rest_position: anchor,
                    offset: Vec3::ZERO,
                    velocity: Vec3::ZERO,
                    stiffness: Vec3::new(260.0, 220.0, 280.0),
                    damping: 18.0,
                    max_displacement: 0.006,
                },
                JiggleBone {
                    role: "primary_mass",
                    rest_position: anchor + Vec3::new(0.0, -0.015, 0.035),
                    offset: Vec3::ZERO,
                    velocity: Vec3::ZERO,
                    stiffness: Vec3::new(140.0, 110.0, 160.0),
                    damping: 11.0,
                    max_displacement: 0.018,
                },
                JiggleBone {
                    role: "secondary_follow",
                    rest_position: anchor + Vec3::new(0.0, -0.025, 0.060),
                    offset: Vec3::ZERO,
                    velocity: Vec3::ZERO,
                    stiffness: Vec3::new(110.0, 90.0, 130.0),
                    damping: 9.5,
                    max_displacement: 0.022,
                },
                JiggleBone {
                    role: "tip_damper",
                    rest_position: anchor + Vec3::new(0.0, -0.030, 0.075),
                    offset: Vec3::ZERO,
                    velocity: Vec3::ZERO,
                    stiffness: Vec3::new(95.0, 80.0, 110.0),
                    damping: 12.0,
                    max_displacement: 0.024,
                },
            ],
        }
    }

    /// Advances all 4 coupled spring bones by `dt` under an external acceleration (e.g. torso motion).
    pub fn step(&mut self, dt: f32, external_accel: Vec3) {
        let dt = dt.clamp(1e-4, 1.0 / 30.0);
        let mut parent_offset = Vec3::ZERO;
        for b in &mut self.bones {
            let coupled_target = parent_offset * self.coupling;
            let disp = b.offset - coupled_target;
            let spring_force = -Vec3::new(
                disp.x * b.stiffness.x,
                disp.y * b.stiffness.y,
                disp.z * b.stiffness.z,
            );
            let damp_force = -b.velocity * b.damping;
            b.velocity += (spring_force + damp_force + external_accel) * dt;
            b.offset += b.velocity * dt;
            let len = b.offset.length();
            if len > b.max_displacement {
                b.offset = b.offset * (b.max_displacement / len);
                b.velocity *= 0.4;
            }
            parent_offset = b.offset;
        }
    }
}

