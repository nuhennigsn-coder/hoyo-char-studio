pub mod glb;
pub mod pmx;
pub mod vlad;
pub mod vrm;

use glam::{Vec2, Vec3};
use hcs_core::{Mesh, Vertex};
use std::path::Path;
use thiserror::Error;

pub use glb::{write_glb, GlbError};
pub use pmx::{load_pmx, load_pmx_document, PmxError};
pub use vlad::{read_vlad, write_vlad, VladDocument, VladError, VladTexture};
pub use vrm::write_vrm1;

#[derive(Debug, Error)]
pub enum IoError {
    #[error("unsupported mesh format: {0}")]
    UnsupportedFormat(String),
    #[error("failed to load OBJ: {0}")]
    Obj(#[from] tobj::LoadError),
    #[error("failed to load glTF/GLB: {0}")]
    Gltf(#[from] gltf::Error),
    #[error("failed to load PMX: {0}")]
    Pmx(#[from] PmxError),
    #[error("failed to load VLAD: {0}")]
    Vlad(#[from] VladError),
    #[error("mesh file contains no renderable geometry")]
    EmptyScene,
}

/// Loads one or more meshes from `.vlad`, `.pmx`, `.obj`, `.gltf`, or `.glb`.
pub fn load_meshes(path: impl AsRef<Path>) -> Result<Vec<Mesh>, IoError> {
    let path = path.as_ref();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let meshes = match ext.as_str() {
        "vlad" => read_vlad(path)?.meshes,
        "pmx" => load_pmx(path)?,
        "obj" => load_obj(path)?,
        "gltf" | "glb" => load_gltf(path)?,
        other => return Err(IoError::UnsupportedFormat(other.to_string())),
    };

    if meshes.is_empty() {
        return Err(IoError::EmptyScene);
    }
    Ok(meshes)
}

pub fn load_obj(path: impl AsRef<Path>) -> Result<Vec<Mesh>, IoError> {
    let (models, _materials) = tobj::load_obj(
        path.as_ref(),
        &tobj::LoadOptions {
            triangulate: true,
            single_index: true,
            ..Default::default()
        },
    )?;

    let mut out = Vec::with_capacity(models.len());
    for model in models {
        let m = &model.mesh;
        let vcount = m.positions.len() / 3;
        let has_normals = m.normals.len() == m.positions.len();
        let has_uvs = m.texcoords.len() == vcount * 2;

        let mut vertices = Vec::with_capacity(vcount);
        for i in 0..vcount {
            let pos = Vec3::new(
                m.positions[i * 3],
                m.positions[i * 3 + 1],
                m.positions[i * 3 + 2],
            );
            let normal = if has_normals {
                Vec3::new(m.normals[i * 3], m.normals[i * 3 + 1], m.normals[i * 3 + 2])
            } else {
                Vec3::Y
            };
            let uv = if has_uvs {
                Vec2::new(m.texcoords[i * 2], 1.0 - m.texcoords[i * 2 + 1])
            } else {
                Vec2::ZERO
            };
            vertices.push(Vertex::new(pos, normal, uv));
        }

        if !has_normals {
            recompute_face_normals(&mut vertices, &m.indices);
        }

        out.push(Mesh::new(model.name, vertices, m.indices.clone()));
    }

    Ok(out)
}

pub fn load_gltf(path: impl AsRef<Path>) -> Result<Vec<Mesh>, IoError> {
    let (doc, buffers, _images) = gltf::import(path.as_ref())?;
    let mut out = Vec::new();

    for mesh in doc.meshes() {
        let base_name = mesh.name().unwrap_or("gltf_mesh").to_string();
        for (prim_idx, prim) in mesh.primitives().enumerate() {
            let reader = prim.reader(|buffer| Some(&buffers[buffer.index()]));
            let Some(positions) = reader.read_positions() else {
                continue;
            };
            let positions: Vec<[f32; 3]> = positions.collect();
            let normals: Option<Vec<[f32; 3]>> =
                reader.read_normals().map(|it| it.collect());
            let uvs: Option<Vec<[f32; 2]>> =
                reader.read_tex_coords(0).map(|tc| tc.into_f32().collect());
            let indices: Vec<u32> = match reader.read_indices() {
                Some(idx) => idx.into_u32().collect(),
                None => (0..positions.len() as u32).collect(),
            };

            let mut vertices = Vec::with_capacity(positions.len());
            for (i, pos) in positions.iter().enumerate() {
                let n = normals
                    .as_ref()
                    .and_then(|ns| ns.get(i))
                    .map(|n| Vec3::from_array(*n))
                    .unwrap_or(Vec3::Y);
                let uv = uvs
                    .as_ref()
                    .and_then(|ts| ts.get(i))
                    .map(|t| Vec2::from_array(*t))
                    .unwrap_or(Vec2::ZERO);
                vertices.push(Vertex::new(Vec3::from_array(*pos), n, uv));
            }

            if normals.is_none() {
                recompute_face_normals(&mut vertices, &indices);
            }

            let name = if prim_idx == 0 {
                base_name.clone()
            } else {
                format!("{base_name}_{prim_idx}")
            };
            out.push(Mesh::new(name, vertices, indices));
        }
    }

    Ok(out)
}

fn recompute_face_normals(vertices: &mut [Vertex], indices: &[u32]) {
    let mut accum = vec![Vec3::ZERO; vertices.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
            continue;
        }
        let p0 = Vec3::from_array(vertices[i0].position);
        let p1 = Vec3::from_array(vertices[i1].position);
        let p2 = Vec3::from_array(vertices[i2].position);
        let fnrm = (p1 - p0).cross(p2 - p0);
        accum[i0] += fnrm;
        accum[i1] += fnrm;
        accum[i2] += fnrm;
    }
    for (v, n) in vertices.iter_mut().zip(accum) {
        let norm = n.normalize_or_zero();
        if norm.length_squared() > 0.0 {
            v.normal = norm.to_array();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_inline_obj_file() {
        let tmp = std::env::temp_dir().join("hcs_io_test_tri.obj");
        std::fs::write(
            &tmp,
            "o Tri\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n",
        )
        .unwrap();
        let meshes = load_meshes(&tmp).unwrap();
        std::fs::remove_file(&tmp).ok();
        assert_eq!(meshes.len(), 1);
        assert_eq!(meshes[0].vertices.len(), 3);
        assert_eq!(meshes[0].indices.len(), 3);
    }
}
