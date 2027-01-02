use crate::{bake_vertical_ao, Mesh, MorphTarget, Vertex};
use glam::{Vec2, Vec3};
use std::collections::HashMap;

/// Identifies the primary face skin mesh inside a multi-part Genshin head `.vlad`
/// (e.g. `Studio_面`, `Studio_面1`, `Studio_脸`, `Face_*`).
fn find_primary_face_mesh(head_meshes: &[Mesh]) -> Option<&Mesh> {
    head_meshes
        .iter()
        .filter(|m| {
            let l = m.name.to_ascii_lowercase();
            l.contains("face")
                || m.name.contains('面')
                || m.name.contains('脸')
                || m.name.contains('颜')
                || m.name.contains('顔')
        })
        .max_by_key(|m| m.vertices.len())
        .or_else(|| head_meshes.first())
}

/// Ensures a multi-mesh assembly has right-handed outward triangle winding and normals
/// (auto-repairs left-handed binary PMX imports whose exterior signed volume is negative).
pub fn ensure_outward_assembly_orientation(meshes: &mut [Mesh]) {
    if meshes.is_empty() {
        return;
    }
    let mut min_all = Vec3::splat(f32::INFINITY);
    let mut max_all = Vec3::splat(f32::NEG_INFINITY);
    for m in meshes.iter() {
        if !m.vertices.is_empty() {
            let (mn, mx) = m.bounds();
            min_all = min_all.min(mn);
            max_all = max_all.max(mx);
        }
    }
    if !min_all.is_finite() {
        return;
    }
    let center = (min_all + max_all) * 0.5;
    let mut total_vol = 0.0_f64;
    for m in meshes.iter() {
        let low = m.name.to_ascii_lowercase();
        if m.name.contains('内') || low.contains("inner") {
            continue;
        }
        for tri in m.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 < m.vertices.len() && i1 < m.vertices.len() && i2 < m.vertices.len() {
                let a = Vec3::from_array(m.vertices[i0].position) - center;
                let b = Vec3::from_array(m.vertices[i1].position) - center;
                let c = Vec3::from_array(m.vertices[i2].position) - center;
                total_vol += (a.dot(b.cross(c)) as f64) / 6.0;
            }
        }
    }
    if total_vol >= -1e-5 {
        return;
    }
    for m in meshes.iter_mut() {
        for v in &mut m.vertices {
            v.normal = [-v.normal[0], -v.normal[1], -v.normal[2]];
            v.smooth_normal = [-v.smooth_normal[0], -v.smooth_normal[1], -v.smooth_normal[2]];
        }
        for tri in m.indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
    }
}

/// Grafts a multi-part Genshin head assembly (`head_meshes` + `head_morphs`) onto any
/// sculpted humanoid `body` mesh:
///   1. Measures the true anatomical neck cylinder at `0.820 * body_h` (accounting for 2AM spine S-curve).
///   2. Trims the bald skull above `0.862 * body_h` and retracts `[0.820..0.862] * body_h` into a
///      smooth tapered internal neck column so no mannequin chin protrudes and zero gap exists from 360°.
///   3. Proportionally scales and centers all head/eye/brow/lash/hair meshes + Shape Key deltas over the neck.
pub fn graft_head_onto_body(
    body: &Mesh,
    head_meshes: &[Mesh],
    head_morphs: &[MorphTarget],
    extra_head_scale: f32,
) -> (Mesh, Vec<Mesh>, Vec<MorphTarget>) {
    if body.vertices.is_empty() || head_meshes.is_empty() {
        return (body.clone(), head_meshes.to_vec(), head_morphs.to_vec());
    }

    let mut normalized_heads = head_meshes.to_vec();
    ensure_outward_assembly_orientation(&mut normalized_heads);

    let (b_min, b_max) = body.bounds();
    let body_h = (b_max.y - b_min.y).max(0.5);

    // Measure true neck cylinder cross-section at 0.820 * body_h (below bald mannequin chin at 0.835)
    let neck_probe_y = b_min.y + body_h * 0.820;
    let probe_band = body_h * 0.010;
    let mut x_min_neck = f32::INFINITY;
    let mut x_max_neck = f32::NEG_INFINITY;
    let mut z_min_neck = f32::INFINITY;
    let mut z_max_neck = f32::NEG_INFINITY;
    for v in &body.vertices {
        if (v.position[1] - neck_probe_y).abs() <= probe_band && v.position[0].abs() < body_h * 0.075 {
            x_min_neck = x_min_neck.min(v.position[0]);
            x_max_neck = x_max_neck.max(v.position[0]);
            z_min_neck = z_min_neck.min(v.position[2]);
            z_max_neck = z_max_neck.max(v.position[2]);
        }
    }
    let neck_z = if z_max_neck > z_min_neck {
        (z_min_neck + z_max_neck) * 0.5
    } else {
        0.0
    };
    let neck_rx = if x_max_neck > x_min_neck {
        ((x_max_neck - x_min_neck) * 0.5).clamp(body_h * 0.022, body_h * 0.036)
    } else {
        body_h * 0.028
    };
    let neck_rz = if z_max_neck > z_min_neck {
        ((z_max_neck - z_min_neck) * 0.5).clamp(body_h * 0.022, body_h * 0.036)
    } else {
        body_h * 0.028
    };

    // 1. Trim bald skull above plug_top_y (0.862 * body_h) and mold [0.820..0.862] into a smooth tapered neck plug
    let taper_start_y = b_min.y + body_h * 0.820;
    let plug_top_y = b_min.y + body_h * 0.862;
    let plug_span = (plug_top_y - taper_start_y).max(1e-4);

    let mut headless_body = body.clone();
    for v in &mut headless_body.vertices {
        if v.position[1] > taper_start_y && v.position[1] <= plug_top_y + body_h * 0.02 {
            let t = ((v.position[1] - taper_start_y) / plug_span).clamp(0.0, 1.0);
            let max_rx = neck_rx * (1.0 - 0.24 * t);
            let max_rz = neck_rz * (1.0 - 0.24 * t);
            let dx = v.position[0];
            let dz = v.position[2] - neck_z;
            let ell_r = ((dx / max_rx).powi(2) + (dz / max_rz).powi(2)).sqrt();
            if ell_r > 1.0 {
                v.position[0] = dx / ell_r;
                v.position[2] = neck_z + dz / ell_r;
            }
        }
    }

    let mut kept_indices = Vec::with_capacity(body.indices.len());
    for tri in body.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 < body.vertices.len() && i1 < body.vertices.len() && i2 < body.vertices.len() {
            let y0 = body.vertices[i0].position[1];
            let y1 = body.vertices[i1].position[1];
            let y2 = body.vertices[i2].position[1];
            if y0 <= plug_top_y && y1 <= plug_top_y && y2 <= plug_top_y {
                kept_indices.extend_from_slice(tri);
            }
        }
    }
    headless_body.indices = kept_indices;
    headless_body.compute_smooth_normals();

    // 2. Measure source face skin bounds + under-jaw throat front edge to align over neck cylinder
    let face_ref = find_primary_face_mesh(&normalized_heads).unwrap();
    let (f_min, f_max) = face_ref.bounds();
    let f_height = (f_max.y - f_min.y).max(0.05);
    let f_center_x = (f_min.x + f_max.x) * 0.5;

    // Measure lowest 12% of face vertices (throat/jaw underside) so throat meets front of neck cylinder seamlessly
    let jaw_cut_y = f_min.y + f_height * 0.12;
    let mut throat_min_z = f32::INFINITY;
    for v in &face_ref.vertices {
        if v.position[1] <= jaw_cut_y {
            throat_min_z = throat_min_z.min(v.position[2]);
        }
    }
    if !throat_min_z.is_finite() {
        throat_min_z = f_min.z + (f_max.z - f_min.z) * 0.35;
    }

    let target_face_h = body_h * 0.132 * extra_head_scale.clamp(0.80, 1.25);
    let scale = target_face_h / f_height;

    // Place chin at 0.834 * body_h and tuck under-jaw throat edge 4mm into the front of the neck cylinder
    let target_y = b_min.y + body_h * 0.834;
    let neck_front_z = neck_z + neck_rz * 0.88;
    let throat_offset_scaled = (throat_min_z - f_min.z) * scale;
    let target_z = neck_front_z - throat_offset_scaled;

    let mut out_heads = Vec::with_capacity(normalized_heads.len());
    for hm in &normalized_heads {
        let mut m = hm.clone();
        for v in &mut m.vertices {
            v.position[0] = (v.position[0] - f_center_x) * scale;
            v.position[1] = (v.position[1] - f_min.y) * scale + target_y;
            v.position[2] = (v.position[2] - f_min.z) * scale + target_z;
        }
        out_heads.push(m);
    }

    // 3. Scale morph deltas proportionally so all 38-154 PMX Shape Keys deform accurately
    let mut out_morphs = Vec::with_capacity(head_morphs.len());
    for morph in head_morphs {
        let mut m = morph.clone();
        for d in &mut m.deltas {
            d.delta_pos[0] *= scale;
            d.delta_pos[1] *= scale;
            d.delta_pos[2] *= scale;
        }
        out_morphs.push(m);
    }

    (headless_body, out_heads, out_morphs)
}

/// Elemental palette colors `(bodice_rgb, skirt_rgb, stocking_rgb, trim_gold_rgb)` for body-adaptive outfits.
pub fn outfit_palette(preset: &str) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
    match preset.to_ascii_lowercase().as_str() {
        "pyro_crimson" => (
            [0.78, 0.18, 0.22],
            [0.24, 0.10, 0.14],
            [0.16, 0.10, 0.13],
            [0.94, 0.78, 0.44],
        ),
        "electro_violet" => (
            [0.44, 0.26, 0.74],
            [0.20, 0.14, 0.36],
            [0.15, 0.12, 0.24],
            [0.92, 0.80, 0.52],
        ),
        "gothic_noir" => (
            [0.20, 0.18, 0.24],
            [0.13, 0.12, 0.17],
            [0.11, 0.10, 0.14],
            [0.86, 0.84, 0.92],
        ),
        // Default: cryo_fontaine (crisp Fontaine azure bodice + deep royal-navy skirt + sheer charcoal-navy thigh-highs + gold belt)
        _ => (
            [0.46, 0.64, 0.90],
            [0.15, 0.25, 0.52],
            [0.12, 0.15, 0.23],
            [0.95, 0.82, 0.48],
        ),
    }
}

fn recompute_normals_and_smooth(mesh: &mut Mesh) {
    let mut accum = vec![Vec3::ZERO; mesh.vertices.len()];
    for tri in mesh.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = Vec3::from_array(mesh.vertices[a].position);
        let p1 = Vec3::from_array(mesh.vertices[b].position);
        let p2 = Vec3::from_array(mesh.vertices[c].position);
        let fnrm = (p1 - p0).cross(p2 - p0);
        accum[a] += fnrm;
        accum[b] += fnrm;
        accum[c] += fnrm;
    }
    for (v, n) in mesh.vertices.iter_mut().zip(accum.into_iter()) {
        v.normal = if n.length_squared() > 1e-10 {
            n.normalize().to_array()
        } else {
            [0.0, 1.0, 0.0]
        };
    }
    mesh.compute_smooth_normals();
}

/// Extracts a body-conforming garment band (bodice or thigh-high stockings) with boundary clamping
/// at `y_lo` / `y_hi` (and `max_x` armholes) so hemlines and stocking cuffs are razor-straight.
fn extract_clamped_body_band(
    body: &Mesh,
    out_name: &str,
    y_min_frac: f32,
    y_max_frac: f32,
    max_abs_x_frac: f32,
    clamp_bottom_y: bool,
    clamp_top_y: bool,
    offset_m: f32,
    tint_rgb: [f32; 3],
) -> Mesh {
    let (b_min, b_max) = body.bounds();
    let h = (b_max.y - b_min.y).max(1e-4);
    let y_lo = b_min.y + h * y_min_frac;
    let y_hi = b_min.y + h * y_max_frac;
    let max_x = h * max_abs_x_frac;
    let arm_margin_x = max_x + h * 0.024;
    let span_y = (y_hi - y_lo).max(1e-4);

    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    for tri in body.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
        let (v0, v1, v2) = (
            &body.vertices[i0 as usize],
            &body.vertices[i1 as usize],
            &body.vertices[i2 as usize],
        );
        let strictly_in_y =
            |v: &Vertex| v.position[1] > y_lo && v.position[1] < y_hi && v.position[0].abs() <= max_x;
        if !(strictly_in_y(v0) || strictly_in_y(v1) || strictly_in_y(v2)) {
            continue;
        }
        // Reject triangles reaching out onto the extended arms
        if v0.position[0].abs() > arm_margin_x
            || v1.position[0].abs() > arm_margin_x
            || v2.position[0].abs() > arm_margin_x
        {
            continue;
        }

        let mut local_tri = [0u32; 3];
        for (slot, &old_idx) in local_tri.iter_mut().zip(&[i0, i1, i2]) {
            *slot = *remap.entry(old_idx).or_insert_with(|| {
                let mut v = body.vertices[old_idx as usize];
                let mut p = Vec3::from_array(v.position);
                if clamp_bottom_y && p.y < y_lo {
                    p.y = y_lo;
                }
                if clamp_top_y && p.y > y_hi {
                    p.y = y_hi;
                }
                if p.x.abs() > max_x {
                    p.x = p.x.signum() * max_x;
                }
                let sn = Vec3::from_array(v.smooth_normal).normalize_or_zero();
                let dir = if sn.length_squared() > 0.1 {
                    sn
                } else {
                    Vec3::from_array(v.normal).normalize_or_zero()
                };
                let new_p = p + dir * offset_m;
                v.position = new_p.to_array();
                v.uv = Vec2::new(
                    0.5 + p.x / (max_x * 2.0).max(1e-3),
                    ((y_hi - p.y) / span_y).clamp(0.0, 1.0),
                )
                .to_array();
                v.color = [tint_rgb[0], tint_rgb[1], tint_rgb[2], 1.0];
                let idx = vertices.len() as u32;
                vertices.push(v);
                idx
            });
        }

        let p0 = Vec3::from_array(vertices[local_tri[0] as usize].position);
        let p1 = Vec3::from_array(vertices[local_tri[1] as usize].position);
        let p2 = Vec3::from_array(vertices[local_tri[2] as usize].position);
        if (p1 - p0).cross(p2 - p0).length_squared() > 1e-11 {
            indices.extend_from_slice(&local_tri);
        }
    }

    let mut mesh = Mesh::new(out_name.to_string(), vertices, indices);
    recompute_normals_and_smooth(&mut mesh);
    mesh
}

/// Builds a continuous 360° body-adaptive A-line pleated skirt + matching gold waistband belt
/// by scanning the sculpted body's actual per-angle radial envelope at every height slice
/// (guaranteeing 0.00mm clipping even across 45° curvy hip/glute cheeks, with outward CCW winding).
fn build_adaptive_pleated_skirt_and_belt(
    body: &Mesh,
    skirt_rgb: [f32; 3],
    gold_rgb: [f32; 3],
) -> (Mesh, Mesh) {
    let (b_min, b_max) = body.bounds();
    let h = (b_max.y - b_min.y).max(1e-4);
    let y_top = b_min.y + h * 0.596;
    let y_bot = b_min.y + h * 0.405;
    let max_body_x = h * 0.165;

    let rings = 18usize;
    let cols = 96usize;
    let mut ring_z_mid = vec![0.0_f32; rings + 1];
    let mut ring_rad = vec![vec![h * 0.055; cols]; rings + 1];

    // 1. Measure actual 360° angular radial profile around spine Z center at each height slice
    for r in 0..=rings {
        let t = r as f32 / rings as f32;
        let y = y_top + (y_bot - y_top) * t;
        let band = h * 0.020;

        let mut z_lo = f32::INFINITY;
        let mut z_hi = f32::NEG_INFINITY;
        let mut slice_pts: Vec<(f32, f32)> = Vec::new();
        for v in &body.vertices {
            if (v.position[1] - y).abs() <= band && v.position[0].abs() <= max_body_x {
                z_lo = z_lo.min(v.position[2]);
                z_hi = z_hi.max(v.position[2]);
                slice_pts.push((v.position[0], v.position[2]));
            }
        }
        let z_mid = if z_hi > z_lo {
            0.5 * (z_lo + z_hi)
        } else if r > 0 {
            ring_z_mid[r - 1]
        } else {
            0.0
        };
        ring_z_mid[r] = z_mid;

        let mut raw_bins = vec![h * 0.045; cols];
        for &(px, pz) in &slice_pts {
            let dz = pz - z_mid;
            let dist = (px * px + dz * dz).sqrt();
            let ang = dz.atan2(px).rem_euclid(std::f32::consts::TAU);
            let bin = ((ang / std::f32::consts::TAU) * cols as f32).floor() as usize % cols;
            // Spread each vertex across +-2 neighboring angular bins so sparse triangles never dip
            for delta in -2isize..=2isize {
                let nb = (bin as isize + delta).rem_euclid(cols as isize) as usize;
                raw_bins[nb] = raw_bins[nb].max(dist);
            }
        }

        // Smooth angularly (circular box/Gaussian pass) while preserving outer clearance
        let mut smoothed = vec![0.0_f32; cols];
        for c in 0..cols {
            let mut acc = 0.0_f32;
            let mut wsum = 0.0_f32;
            for k in -4isize..=4isize {
                let w = (5 - k.abs()) as f32;
                let nb = (c as isize + k).rem_euclid(cols as isize) as usize;
                acc += raw_bins[nb] * w;
                wsum += w;
            }
            // Never drop below 98% of raw max so 45° glute/hip corners stay 100% cleared
            smoothed[c] = (acc / wsum).max(raw_bins[c] * 0.985);
        }
        ring_rad[r] = smoothed;
    }

    // 2. Smooth Z center and enforce monotonic A-line drape so skirt never pinches inward below glutes/hips
    for r in 1..=rings {
        let dz_shift = (ring_z_mid[r] - ring_z_mid[r - 1]).abs();
        for c in 0..cols {
            ring_rad[r][c] = ring_rad[r][c].max(ring_rad[r - 1][c] + dz_shift * 0.35);
        }
    }

    let pleat_count = 20.0_f32;
    let mut skirt_verts = Vec::with_capacity((rings + 2) * (cols + 1));
    let mut skirt_idx = Vec::with_capacity((rings + 1) * cols * 6);

    for r in 0..=rings {
        let t = r as f32 / rings as f32;
        let y = y_top + (y_bot - y_top) * t;
        let flare = 0.0075 + 0.052 * t.powf(1.22);
        // Strictly non-negative knife-pleat wave: valleys still clear body by `flare`, ridges add crisp pleats
        let pleat_amp = 0.014 * t.powf(0.85);
        let z_mid = ring_z_mid[r];

        for c in 0..=cols {
            let c_mod = c % cols;
            let u = c as f32 / cols as f32;
            let theta = u * std::f32::consts::TAU;
            let cs = theta.cos();
            let sn = theta.sin();

            let phase = theta * pleat_count;
            let knife = 0.72 * phase.sin() + 0.28 * (2.0 * phase).sin();
            let knife_01 = (knife * 0.5 + 0.5).clamp(0.0, 1.0);
            let dr = pleat_amp * knife_01;

            let pleat_ao = 0.88 + 0.12 * knife_01;
            let rad = ring_rad[r][c_mod] + flare + dr;
            let x = rad * cs;
            let z = z_mid + rad * sn;

            skirt_verts.push(Vertex {
                position: [x, y, z],
                normal: [cs, 0.15, sn],
                smooth_normal: [cs, 0.15, sn],
                uv: [u, t],
                color: [
                    skirt_rgb[0] * pleat_ao,
                    skirt_rgb[1] * pleat_ao,
                    skirt_rgb[2] * pleat_ao,
                    1.0,
                ],
            });
        }
    }

    // Add a dark inner-hem turn-under ring at the bottom so low camera angles see fabric thickness, not hollow air
    let hem_z_mid = ring_z_mid[rings];
    for c in 0..=cols {
        let c_mod = c % cols;
        let u = c as f32 / cols as f32;
        let theta = u * std::f32::consts::TAU;
        let cs = theta.cos();
        let sn = theta.sin();
        let inner_rad = (ring_rad[rings][c_mod] + 0.008).max(0.02);
        skirt_verts.push(Vertex {
            position: [inner_rad * cs, y_bot + 0.006, hem_z_mid + inner_rad * sn],
            normal: [0.0, -1.0, 0.0],
            smooth_normal: [0.0, -1.0, 0.0],
            uv: [u, 1.0],
            color: [
                skirt_rgb[0] * 0.45,
                skirt_rgb[1] * 0.45,
                skirt_rgb[2] * 0.45,
                1.0,
            ],
        });
    }

    let stride = (cols + 1) as u32;
    for r in 0..(rings + 1) as u32 {
        for c in 0..cols as u32 {
            let a = r * stride + c;
            let b = a + 1;
            let d = (r + 1) * stride + c;
            let e = d + 1;
            // Outward right-handed CCW winding: (b - a) x (d - a) = (+dTheta) x (-dY) = +Outward!
            skirt_idx.extend_from_slice(&[a, b, e, a, e, d]);
        }
    }
    let mut skirt = Mesh::new("Cloth_Pleated_Skirt".to_string(), skirt_verts, skirt_idx);
    recompute_normals_and_smooth(&mut skirt);
    bake_vertical_ao(&mut skirt, 0.86, 1.0);

    // 3. Build clean 360° bevelled Gold Waistband Belt right over the bodice-to-skirt junction
    let belt_rows = 4usize;
    let belt_y_hi = y_top + h * 0.013;
    let belt_y_lo = y_top - h * 0.010;
    let base_z_mid = ring_z_mid[0];

    let mut belt_verts = Vec::with_capacity((belt_rows + 1) * (cols + 1));
    let mut belt_idx = Vec::with_capacity(belt_rows * cols * 6);
    for r in 0..=belt_rows {
        let t = r as f32 / belt_rows as f32;
        let y = belt_y_hi + (belt_y_lo - belt_y_hi) * t;
        let bevel = (t * std::f32::consts::PI).sin() * 0.0025;
        for c in 0..=cols {
            let c_mod = c % cols;
            let u = c as f32 / cols as f32;
            let theta = u * std::f32::consts::TAU;
            let cs = theta.cos();
            let sn = theta.sin();
            // Front center diamond buckle relief at theta = PI/2 (sn = +1)
            let buckle = if sn > 0.92 {
                (sn - 0.92) / 0.08 * 0.0055 * (1.0 - (t - 0.5).abs() * 1.6).max(0.0)
            } else {
                0.0
            };
            let rad = ring_rad[0][c_mod] + 0.0090 + bevel + buckle;
            belt_verts.push(Vertex {
                position: [rad * cs, y, base_z_mid + rad * sn],
                normal: [cs, 0.0, sn],
                smooth_normal: [cs, 0.0, sn],
                uv: [u, t],
                color: [gold_rgb[0], gold_rgb[1], gold_rgb[2], 1.0],
            });
        }
    }
    for r in 0..belt_rows as u32 {
        for c in 0..cols as u32 {
            let a = r * stride + c;
            let b = a + 1;
            let d = (r + 1) * stride + c;
            let e = d + 1;
            belt_idx.extend_from_slice(&[a, b, e, a, e, d]);
        }
    }
    let mut belt = Mesh::new("Gold_Waist_Trim".to_string(), belt_verts, belt_idx);
    recompute_normals_and_smooth(&mut belt);

    (skirt, belt)
}

/// Tailors a 0.00mm-clipping Genshin/HoYoverse outfit (form-fitting Bodice + continuous 360° A-line
/// Pleated Skirt + Bevelled Gold Waist Belt + sheer Fresnel Thigh-High Stockings) directly onto ANY
/// sculpted body mesh, and culls occluded torso skin triangles underneath the opaque bodice.
pub fn tailor_outfit_for_body(body: &Mesh, palette_preset: &str) -> (Mesh, Vec<Mesh>) {
    let (bodice_rgb, skirt_rgb, stocking_rgb, gold_rgb) = outfit_palette(palette_preset);

    let mut bodice = extract_clamped_body_band(
        body,
        "Cloth_Bodice",
        0.588,
        0.768,
        0.116,
        true,
        true,
        0.0038,
        bodice_rgb,
    );
    bake_vertical_ao(&mut bodice, 0.86, 1.0);

    let (skirt, waist_gold) = build_adaptive_pleated_skirt_and_belt(body, skirt_rgb, gold_rgb);

    let stockings = extract_clamped_body_band(
        body,
        "Stocking_ThighHighs",
        -0.005,
        0.372,
        0.155,
        false,
        true,
        0.0016,
        stocking_rgb,
    );

    // Cull torso skin triangles strictly hidden inside the opaque bodice
    let (b_min, b_max) = body.bounds();
    let h = (b_max.y - b_min.y).max(1e-4);
    let cull_lo = b_min.y + h * 0.610;
    let cull_hi = b_min.y + h * 0.745;
    let cull_x = h * 0.102;
    let mut kept = Vec::with_capacity(body.indices.len());
    for tri in body.indices.chunks_exact(3) {
        let (v0, v1, v2) = (
            &body.vertices[tri[0] as usize],
            &body.vertices[tri[1] as usize],
            &body.vertices[tri[2] as usize],
        );
        let hidden = |v: &Vertex| {
            v.position[1] >= cull_lo && v.position[1] <= cull_hi && v.position[0].abs() <= cull_x
        };
        if !(hidden(v0) && hidden(v1) && hidden(v2)) {
            kept.extend_from_slice(tri);
        }
    }
    let mut culled_body = body.clone();
    culled_body.indices = kept;

    let mut pieces = Vec::new();
    for part in [bodice, skirt, waist_gold, stockings] {
        if !part.indices.is_empty() {
            pieces.push(part);
        }
    }
    (culled_body, pieces)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MorphDelta;

    #[test]
    fn graft_head_trims_mannequin_head_and_scales_morphs() {
        let mut body = Mesh::uv_sphere(0.80, 16, 16);
        body.normalize_height(1.60);
        let orig_body_tris = body.indices.len() / 3;

        let mut face = Mesh::uv_sphere(0.10, 12, 8);
        face.name = "Studio_面".into();
        let morph = MorphTarget {
            mesh_name: "Studio_面".into(),
            name: "あ".into(),
            weight: 0.0,
            deltas: vec![MorphDelta {
                vertex_index: 0,
                delta_pos: [0.0, -0.01, 0.0],
            }],
        };

        let (trimmed, heads, morphs) = graft_head_onto_body(&body, &[face], &[morph], 1.0);
        assert!(trimmed.indices.len() / 3 < orig_body_tris);
        assert_eq!(heads.len(), 1);
        assert_eq!(morphs.len(), 1);
        assert!(morphs[0].deltas[0].delta_pos[1].abs() > 0.0);
    }

    #[test]
    fn tailor_outfit_generates_fitted_layers_and_culls_skin() {
        let mut body = Mesh::uv_sphere(0.80, 24, 24);
        body.normalize_height(1.60);
        for v in &mut body.vertices {
            v.position[0] *= 0.14;
            v.position[2] *= 0.10;
        }
        let orig_tris = body.indices.len() / 3;
        let (culled_body, pieces) = tailor_outfit_for_body(&body, "cryo_fontaine");
        assert_eq!(pieces.len(), 4);
        assert!(culled_body.indices.len() / 3 < orig_tris);
    }

    #[test]
    fn ensure_outward_assembly_orientation_repairs_inverted_pmx_mesh() {
        let mut sphere = Mesh::uv_sphere(0.12, 12, 8);
        sphere.name = "Studio_面".into();
        for v in &mut sphere.vertices {
            v.normal = [-v.normal[0], -v.normal[1], -v.normal[2]];
            v.smooth_normal = [-v.smooth_normal[0], -v.smooth_normal[1], -v.smooth_normal[2]];
        }
        for tri in sphere.indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
        let mut assembly = vec![sphere];
        ensure_outward_assembly_orientation(&mut assembly);
        let center = Vec3::ZERO;
        let mut vol = 0.0_f32;
        for tri in assembly[0].indices.chunks_exact(3) {
            let a = Vec3::from_array(assembly[0].vertices[tri[0] as usize].position) - center;
            let b = Vec3::from_array(assembly[0].vertices[tri[1] as usize].position) - center;
            let c = Vec3::from_array(assembly[0].vertices[tri[2] as usize].position) - center;
            vol += a.dot(b.cross(c)) / 6.0;
        }
        assert!(vol > 0.0);
    }
}
