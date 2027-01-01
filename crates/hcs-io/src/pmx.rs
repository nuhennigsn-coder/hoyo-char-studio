use glam::{Vec2, Vec3};
use hcs_core::{Mesh, Vertex};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PmxError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid PMX magic bytes (expected 'PMX ')")]
    InvalidMagic,
    #[error("unsupported PMX version: {0}")]
    UnsupportedVersion(f32),
    #[error("invalid PMX globals length: {0}")]
    InvalidGlobals(u8),
    #[error("invalid PMX weight deform type: {0}")]
    InvalidDeformType(u8),
    #[error("invalid PMX index size: {0}")]
    InvalidIndexSize(u8),
}

struct PmxGlobals {
    encoding: u8, // 0 = UTF-16LE, 1 = UTF-8
    additional_uvs: u8,
    vertex_index_size: u8,
    texture_index_size: u8,
    material_index_size: u8,
    bone_index_size: u8,
    morph_index_size: u8,
    rigidbody_index_size: u8,
}

/// Loads a PMX 2.0 / 2.1 binary model into a full `VladDocument` (meshes + textures).
pub fn load_pmx_document(path: impl AsRef<Path>) -> Result<crate::VladDocument, PmxError> {
    let path = path.as_ref();
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let file = File::open(path)?;
    let mut r = BufReader::new(file);

    // Header
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"PMX " {
        return Err(PmxError::InvalidMagic);
    }

    let version = read_f32(&mut r)?;
    if !(1.99..=2.11).contains(&version) {
        return Err(PmxError::UnsupportedVersion(version));
    }

    let globals_count = read_u8(&mut r)?;
    if globals_count < 8 {
        return Err(PmxError::InvalidGlobals(globals_count));
    }
    let mut g = vec![0u8; globals_count as usize];
    r.read_exact(&mut g)?;

    let globals = PmxGlobals {
        encoding: g[0],
        additional_uvs: g[1],
        vertex_index_size: g[2],
        texture_index_size: g[3],
        material_index_size: g[4],
        bone_index_size: g[5],
        morph_index_size: g[6],
        rigidbody_index_size: g[7],
    };

    // Model info (name JP, name EN, comment JP, comment EN)
    let model_name_jp = read_text(&mut r, globals.encoding)?;
    let model_name_en = read_text(&mut r, globals.encoding)?;
    let _comment_jp = read_text(&mut r, globals.encoding)?;
    let _comment_en = read_text(&mut r, globals.encoding)?;

    let model_name = if !model_name_en.trim().is_empty() {
        model_name_en
    } else if !model_name_jp.trim().is_empty() {
        model_name_jp
    } else {
        "pmx_model".to_string()
    };

    // Vertices
    let vertex_count = read_i32(&mut r)?.max(0) as usize;
    let mut vertices = Vec::with_capacity(vertex_count);

    for _ in 0..vertex_count {
        let px = read_f32(&mut r)?;
        let py = read_f32(&mut r)?;
        let pz = read_f32(&mut r)?;
        let nx = read_f32(&mut r)?;
        let ny = read_f32(&mut r)?;
        let nz = read_f32(&mut r)?;
        let u = read_f32(&mut r)?;
        let v = read_f32(&mut r)?;

        // Skip additional UVs (each is vec4<f32> = 16 bytes)
        skip_bytes(&mut r, globals.additional_uvs as usize * 16)?;

        // Skip bone weight deform data
        let deform_type = read_u8(&mut r)?;
        let bs = globals.bone_index_size as usize;
        match deform_type {
            0 => skip_bytes(&mut r, bs)?,                  // BDEF1
            1 => skip_bytes(&mut r, bs * 2 + 4)?,          // BDEF2
            2 => skip_bytes(&mut r, bs * 4 + 16)?,         // BDEF4
            3 => skip_bytes(&mut r, bs * 2 + 4 + 36)?,     // SDEF (C, R0, R1)
            4 => skip_bytes(&mut r, bs * 4 + 16)?,         // QDEF (PMX 2.1)
            other => return Err(PmxError::InvalidDeformType(other)),
        }

        // Edge scale -> store in vertex alpha for Inverted Hull outline thickness mask
        let edge_scale = read_f32(&mut r)?.clamp(0.0, 4.0);

        // MMD/PMX uses 1 unit = 0.08 m and left-handed Z; scale to meters & flip Z for RH viewport
        const PMX_TO_METERS: f32 = 0.08;
        let mut vert = Vertex::new(
            Vec3::new(px * PMX_TO_METERS, py * PMX_TO_METERS, -pz * PMX_TO_METERS),
            Vec3::new(nx, ny, -nz),
            Vec2::new(u, v),
        );
        vert.color = [1.0, 1.0, 1.0, edge_scale];
        vertices.push(vert);
    }

    // Indices (flip winding because Z was negated)
    let index_count = read_i32(&mut r)?.max(0) as usize;
    let mut all_indices = Vec::with_capacity(index_count);
    for _ in 0..index_count {
        let idx = read_vertex_index(&mut r, globals.vertex_index_size)?;
        all_indices.push(idx);
    }
    for tri in all_indices.chunks_exact_mut(3) {
        tri.swap(1, 2);
    }

    let _ = globals.material_index_size;
    let _ = globals.morph_index_size;
    let _ = globals.rigidbody_index_size;

    let mut meshes = Vec::new();
    let mut textures = Vec::new();

    if let Ok(tex_count) = read_i32(&mut r) {
        let mut seen_paths = std::collections::HashSet::new();
        for _ in 0..tex_count.max(0) {
            let rel = read_text(&mut r, globals.encoding)?;
            let normalized = rel.replace('\\', "/");
            if !seen_paths.insert(normalized.clone()) {
                continue;
            }
            let full_path = base_dir.join(&normalized);
            if let Some(vt) = load_pmx_texture(&full_path, &normalized) {
                textures.push(vt);
            }
        }

        // Materials -> split into one Mesh per material for clean per-part NPR shading
        if let Ok(mat_count) = read_i32(&mut r) {
            let mut cursor = 0usize;
            for mat_i in 0..mat_count.max(0) {
                let name_jp = read_text(&mut r, globals.encoding)?;
                let name_en = read_text(&mut r, globals.encoding)?;
                let mat_name = if !name_en.trim().is_empty() {
                    name_en
                } else if !name_jp.trim().is_empty() {
                    name_jp
                } else {
                    format!("{model_name}_mat_{mat_i}")
                };

                // diffuse(16) + specular(12) + spec_power(4) + ambient(12) + flags(1) + edge_color(16) + edge_size(4) = 65 bytes
                skip_bytes(&mut r, 65)?;
                // texture index + sphere texture index
                skip_bytes(&mut r, globals.texture_index_size as usize * 2)?;
                let _sphere_mode = read_u8(&mut r)?;
                let toon_flag = read_u8(&mut r)?;
                if toon_flag == 0 {
                    skip_bytes(&mut r, globals.texture_index_size as usize)?;
                } else {
                    let _toon_idx = read_u8(&mut r)?;
                }
                let _memo = read_text(&mut r, globals.encoding)?;
                let mat_index_count = read_i32(&mut r)?.max(0) as usize;

                let end = (cursor + mat_index_count).min(all_indices.len());
                if end > cursor {
                    let sub = extract_submesh(&mat_name, &vertices, &all_indices[cursor..end]);
                    meshes.push(sub);
                }
                cursor = end;
            }
        }
    }

    if meshes.is_empty() && !vertices.is_empty() {
        meshes.push(Mesh::new(model_name, vertices, all_indices));
    }

    Ok(crate::VladDocument {
        manifest: None,
        meshes,
        morphs: Vec::new(),
        textures,
    })
}

/// Loads a PMX 2.0 / 2.1 binary model and returns its `Mesh`es.
pub fn load_pmx(path: impl AsRef<Path>) -> Result<Vec<Mesh>, PmxError> {
    Ok(load_pmx_document(path)?.meshes)
}

fn load_pmx_texture(full_path: &Path, rel_name: &str) -> Option<crate::VladTexture> {
    let raw = std::fs::read(full_path).ok()?;
    let name = Path::new(rel_name)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(rel_name)
        .to_string();
    let low = name.to_ascii_lowercase();
    let (role, color_space) = if low.contains("sdf") || low.contains("lightmap") {
        ("face_sdf".to_string(), 2u8)
    } else if low.contains("ramp") || low.contains("toon") {
        ("ramp".to_string(), 0u8)
    } else {
        ("albedo".to_string(), 0u8)
    };

    // Fast path: already PNG
    if raw.starts_with(&[0x89, b'P', b'N', b'G']) {
        let img = image::load_from_memory_with_format(&raw, image::ImageFormat::Png).ok()?;
        return Some(crate::VladTexture {
            name,
            role,
            mime: "image/png".into(),
            color_space,
            width: img.width(),
            height: img.height(),
            data: raw,
        });
    }

    // Convert TGA / BMP / JPEG to PNG for uniform AI-first .vtex compatibility
    let img = image::load_from_memory(&raw).ok()?;
    let (w, h) = (img.width(), img.height());
    let mut png_bytes = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)
        .ok()?;
    Some(crate::VladTexture {
        name,
        role,
        mime: "image/png".into(),
        color_space,
        width: w,
        height: h,
        data: png_bytes,
    })
}

fn extract_submesh(name: &str, all_verts: &[Vertex], slice_indices: &[u32]) -> Mesh {
    use std::collections::HashMap;
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut verts = Vec::new();
    let mut indices = Vec::with_capacity(slice_indices.len());

    for &old_idx in slice_indices {
        let Some(v) = all_verts.get(old_idx as usize) else {
            continue;
        };
        let new_idx = *remap.entry(old_idx).or_insert_with(|| {
            let id = verts.len() as u32;
            verts.push(*v);
            id
        });
        indices.push(new_idx);
    }

    Mesh::new(name, verts, indices)
}

fn read_u8(r: &mut impl Read) -> Result<u8, PmxError> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_i32(r: &mut impl Read) -> Result<i32, PmxError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_f32(r: &mut impl Read) -> Result<f32, PmxError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn skip_bytes(r: &mut impl Read, n: usize) -> Result<(), PmxError> {
    if n == 0 {
        return Ok(());
    }
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf)?;
    Ok(())
}

fn read_vertex_index(r: &mut impl Read, size: u8) -> Result<u32, PmxError> {
    match size {
        1 => Ok(read_u8(r)? as u32),
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(u16::from_le_bytes(b) as u32)
        }
        4 => Ok(read_i32(r)?.max(0) as u32),
        other => Err(PmxError::InvalidIndexSize(other)),
    }
}

fn read_text(r: &mut impl Read, encoding: u8) -> Result<String, PmxError> {
    let len = read_i32(r)?.max(0) as usize;
    let mut raw = vec![0u8; len];
    r.read_exact(&mut raw)?;
    if encoding == 1 {
        Ok(String::from_utf8_lossy(&raw).into_owned())
    } else {
        let u16s: Vec<u16> = raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        Ok(String::from_utf16_lossy(&u16s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_pmx_str_utf8(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as i32).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_synthetic_pmx_20_binary() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"PMX ");
        buf.extend_from_slice(&2.0f32.to_le_bytes());
        buf.push(8); // globals count
        buf.extend_from_slice(&[1, 0, 2, 1, 1, 1, 1, 1]); // UTF-8, 0 add_uv, u16 v_idx, u8 others

        write_pmx_str_utf8(&mut buf, "TestJP");
        write_pmx_str_utf8(&mut buf, "GenshinChar");
        write_pmx_str_utf8(&mut buf, "");
        write_pmx_str_utf8(&mut buf, "");

        // 3 vertices
        buf.extend_from_slice(&3i32.to_le_bytes());
        for (x, y, z) in [(0.0f32, 0.0f32, 0.0f32), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)] {
            buf.extend_from_slice(&x.to_le_bytes());
            buf.extend_from_slice(&y.to_le_bytes());
            buf.extend_from_slice(&z.to_le_bytes());
            buf.extend_from_slice(&0.0f32.to_le_bytes());
            buf.extend_from_slice(&0.0f32.to_le_bytes());
            buf.extend_from_slice(&1.0f32.to_le_bytes());
            buf.extend_from_slice(&0.5f32.to_le_bytes());
            buf.extend_from_slice(&0.5f32.to_le_bytes());
            buf.push(0); // BDEF1
            buf.push(0); // bone index 0
            buf.extend_from_slice(&1.0f32.to_le_bytes()); // edge scale
        }

        // 3 indices (u16)
        buf.extend_from_slice(&3i32.to_le_bytes());
        for idx in [0u16, 1, 2] {
            buf.extend_from_slice(&idx.to_le_bytes());
        }

        // 0 textures
        buf.extend_from_slice(&0i32.to_le_bytes());

        // 1 material
        buf.extend_from_slice(&1i32.to_le_bytes());
        write_pmx_str_utf8(&mut buf, "顔");
        write_pmx_str_utf8(&mut buf, "Face");
        buf.extend_from_slice(&[0u8; 65]); // colors & flags
        buf.extend_from_slice(&[0u8, 0u8]); // tex + sphere tex
        buf.push(0); // sphere mode
        buf.push(1); // toon flag = internal
        buf.push(0); // toon idx
        write_pmx_str_utf8(&mut buf, ""); // memo
        buf.extend_from_slice(&3i32.to_le_bytes()); // 3 indices

        let tmp = std::env::temp_dir().join("hcs_test_model.pmx");
        let mut f = File::create(&tmp).unwrap();
        f.write_all(&buf).unwrap();
        drop(f);

        let meshes = load_pmx(&tmp).unwrap();
        std::fs::remove_file(&tmp).ok();

        assert_eq!(meshes.len(), 1);
        assert_eq!(meshes[0].name, "Face");
        assert_eq!(meshes[0].vertices.len(), 3);
        assert_eq!(meshes[0].indices, vec![0, 1, 2]);
        assert_eq!(meshes[0].vertices[1].position, [0.0, 0.08, 0.0]); // 0.08m scale + flipped winding
    }
}
