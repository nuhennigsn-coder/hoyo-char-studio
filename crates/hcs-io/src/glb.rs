use hcs_core::Mesh;
use serde_json::json;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum GlbError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("cannot export empty mesh list to GLB")]
    Empty,
}

/// Exports one or more `Mesh`es into a standard binary glTF 2.0 (`.glb`) file
/// compatible with Blender, Unity, Unreal, Three.js, and VRM toolchains.
pub fn write_glb(path: impl AsRef<Path>, meshes: &[Mesh]) -> Result<(), GlbError> {
    if meshes.is_empty() {
        return Err(GlbError::Empty);
    }

    let mut bin = Vec::<u8>::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut gltf_meshes = Vec::new();
    let mut nodes = Vec::new();

    for (mesh_idx, mesh) in meshes.iter().enumerate() {
        let vcount = mesh.vertices.len();
        let icount = mesh.indices.len();

        // 1. POSITION (VEC3 f32)
        pad4(&mut bin, 0);
        let pos_off = bin.len();
        let (min_p, max_p) = mesh.bounds();
        for v in &mesh.vertices {
            bin.extend_from_slice(bytemuck::cast_slice(&v.position));
        }
        let pos_len = bin.len() - pos_off;
        let pos_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": pos_off,
            "byteLength": pos_len,
            "target": 34962
        }));
        let pos_acc = accessors.len();
        accessors.push(json!({
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC3",
            "min": [min_p.x, min_p.y, min_p.z],
            "max": [max_p.x, max_p.y, max_p.z]
        }));

        // 2. NORMAL (VEC3 f32)
        pad4(&mut bin, 0);
        let nrm_off = bin.len();
        for v in &mesh.vertices {
            bin.extend_from_slice(bytemuck::cast_slice(&v.normal));
        }
        let nrm_len = bin.len() - nrm_off;
        let nrm_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": nrm_off,
            "byteLength": nrm_len,
            "target": 34962
        }));
        let nrm_acc = accessors.len();
        accessors.push(json!({
            "bufferView": nrm_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC3"
        }));

        // 3. TEXCOORD_0 (VEC2 f32)
        pad4(&mut bin, 0);
        let uv_off = bin.len();
        for v in &mesh.vertices {
            bin.extend_from_slice(bytemuck::cast_slice(&v.uv));
        }
        let uv_len = bin.len() - uv_off;
        let uv_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": uv_off,
            "byteLength": uv_len,
            "target": 34962
        }));
        let uv_acc = accessors.len();
        accessors.push(json!({
            "bufferView": uv_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC2"
        }));

        // 4. INDICES (SCALAR u32)
        pad4(&mut bin, 0);
        let idx_off = bin.len();
        bin.extend_from_slice(bytemuck::cast_slice(&mesh.indices));
        let idx_len = bin.len() - idx_off;
        let idx_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": idx_off,
            "byteLength": idx_len,
            "target": 34963
        }));
        let idx_acc = accessors.len();
        accessors.push(json!({
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": icount,
            "type": "SCALAR"
        }));

        gltf_meshes.push(json!({
            "name": mesh.name,
            "primitives": [{
                "attributes": {
                    "POSITION": pos_acc,
                    "NORMAL": nrm_acc,
                    "TEXCOORD_0": uv_acc
                },
                "indices": idx_acc,
                "mode": 4
            }]
        }));
        nodes.push(json!({
            "name": mesh.name,
            "mesh": mesh_idx
        }));
    }

    pad4(&mut bin, 0);

    let root = json!({
        "asset": {
            "version": "2.0",
            "generator": "hoyo-char-studio"
        },
        "scene": 0,
        "scenes": [{ "nodes": (0..nodes.len()).collect::<Vec<_>>() }],
        "nodes": nodes,
        "meshes": gltf_meshes,
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": buffer_views,
        "accessors": accessors
    });

    let mut json_bytes = serde_json::to_vec(&root)?;
    pad4(&mut json_bytes, b' ');

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();

    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    // GLB header
    w.write_all(&0x46546C67u32.to_le_bytes())?; // "glTF"
    w.write_all(&2u32.to_le_bytes())?;          // version 2
    w.write_all(&(total_len as u32).to_le_bytes())?;
    // JSON chunk
    w.write_all(&(json_bytes.len() as u32).to_le_bytes())?;
    w.write_all(&0x4E4F534Au32.to_le_bytes())?; // "JSON"
    w.write_all(&json_bytes)?;
    // BIN chunk
    w.write_all(&(bin.len() as u32).to_le_bytes())?;
    w.write_all(&0x004E4942u32.to_le_bytes())?; // "BIN\0"
    w.write_all(&bin)?;
    w.flush()?;
    Ok(())
}

fn pad4(buf: &mut Vec<u8>, byte: u8) {
    while buf.len() % 4 != 0 {
        buf.push(byte);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load_gltf;

    #[test]
    fn glb_export_roundtrips_through_gltf_loader() {
        let mut sphere = Mesh::uv_sphere(0.5, 12, 8);
        sphere.normalize_height(1.68);
        let tmp = std::env::temp_dir().join("hcs_test_export.glb");
        write_glb(&tmp, &[sphere.clone()]).unwrap();
        let reloaded = load_gltf(&tmp).unwrap();
        std::fs::remove_file(&tmp).ok();
        assert_eq!(reloaded.len(), 1);
        assert_eq!(reloaded[0].vertices.len(), sphere.vertices.len());
        assert_eq!(reloaded[0].indices.len(), sphere.indices.len());
    }
}
