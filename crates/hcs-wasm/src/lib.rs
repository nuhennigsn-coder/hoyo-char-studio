//! WebAssembly bridge for HoYo Character Studio (.vlad browser previewer).
//!
//! Compiles cleanly on both native (`cargo test --workspace`) and `wasm32-unknown-unknown`
//! (`cargo build -p hcs-wasm --target wasm32-unknown-unknown --release`).

use serde::{Deserialize, Serialize};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WasmMeshBuffer {
    pub name: String,
    pub shader_mode: String,
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub smooth_normals: Vec<f32>,
    pub uvs: Vec<f32>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WasmScenePayload {
    pub mesh_count: usize,
    pub total_vertices: usize,
    pub total_triangles: usize,
    pub morph_names: Vec<String>,
    pub meshes: Vec<WasmMeshBuffer>,
}

fn read_u32_le(bytes: &[u8], off: &mut usize) -> Result<u32, String> {
    if *off + 4 > bytes.len() {
        return Err("unexpected EOF reading u32".into());
    }
    let v = u32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn read_f32_le(bytes: &[u8], off: &mut usize) -> Result<f32, String> {
    if *off + 4 > bytes.len() {
        return Err("unexpected EOF reading f32".into());
    }
    let v = f32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn infer_shader_mode_name(name: &str) -> &'static str {
    let l = name.to_ascii_lowercase();
    if l.contains("face") || name.contains('颜') || name.contains('顔') || name.contains('脸') {
        "FaceSdf"
    } else if l.contains("eye") || name.contains('目') || name.contains('瞳') || name.contains('眼') {
        "EyeParallax"
    } else if l.contains("hair") || name.contains('髪') || name.contains('发') {
        "HairAngelRing"
    } else if l.contains("stocking") || name.contains('袜') || name.contains('丝') {
        "StockingFresnel"
    } else {
        "RampCel"
    }
}

/// Parses raw `.vlad` v1 bytes in memory (zero filesystem I/O — WASM-safe) into WebGL/WebGPU-ready JSON.
pub fn parse_vlad_bytes_to_json(bytes: &[u8]) -> Result<String, String> {
    if bytes.len() < 16 || &bytes[0..4] != b"VLAD" {
        return Err("invalid .vlad magic header".into());
    }
    let mut off = 8usize;
    let chunk_count = read_u32_le(bytes, &mut off)?;
    off = 16; // 16-byte .vlad v1 header (magic4 + ver2 + flags2 + count4 + reserved4)

    let mut total_vertices = 0usize;
    let mut total_triangles = 0usize;
    let mut meshes = Vec::new();
    let mut morph_names = Vec::new();

    for _ in 0..chunk_count {
        if off + 8 > bytes.len() {
            break;
        }
        let tag = &bytes[off..off + 4];
        off += 4;
        let len = read_u32_le(bytes, &mut off)? as usize;
        let end = (off + len).min(bytes.len());

        if tag == b"MESH" {
            let mut p = off;
            let name_len = read_u32_le(bytes, &mut p)? as usize;
            if p + name_len > end {
                return Err("truncated MESH name".into());
            }
            let name = String::from_utf8_lossy(&bytes[p..p + name_len]).to_string();
            p += name_len;
            let v_count = read_u32_le(bytes, &mut p)? as usize;

            let mut positions = Vec::with_capacity(v_count * 3);
            let mut normals = Vec::with_capacity(v_count * 3);
            let mut smooth_normals = Vec::with_capacity(v_count * 3);
            let mut uvs = Vec::with_capacity(v_count * 2);

            for _ in 0..v_count {
                positions.push(read_f32_le(bytes, &mut p)?);
                positions.push(read_f32_le(bytes, &mut p)?);
                positions.push(read_f32_le(bytes, &mut p)?);
                normals.push(read_f32_le(bytes, &mut p)?);
                normals.push(read_f32_le(bytes, &mut p)?);
                normals.push(read_f32_le(bytes, &mut p)?);
                smooth_normals.push(read_f32_le(bytes, &mut p)?);
                smooth_normals.push(read_f32_le(bytes, &mut p)?);
                smooth_normals.push(read_f32_le(bytes, &mut p)?);
                uvs.push(read_f32_le(bytes, &mut p)?);
                uvs.push(read_f32_le(bytes, &mut p)?);
                p += 16; // skip vertex color RGBA f32x4
            }
            let i_count = read_u32_le(bytes, &mut p)? as usize;
            let mut indices = Vec::with_capacity(i_count);
            for _ in 0..i_count {
                indices.push(read_u32_le(bytes, &mut p)?);
            }

            total_vertices += v_count;
            total_triangles += i_count / 3;
            let shader_mode = infer_shader_mode_name(&name).to_string();
            meshes.push(WasmMeshBuffer {
                name,
                shader_mode,
                positions,
                normals,
                smooth_normals,
                uvs,
                indices,
            });
        } else if tag == b"MRPH" {
            let mut p = off;
            let mesh_name_len = read_u32_le(bytes, &mut p)? as usize;
            p = (p + mesh_name_len).min(end);
            if p + 4 <= end {
                let m_len = read_u32_le(bytes, &mut p)? as usize;
                if p + m_len <= end {
                    morph_names.push(String::from_utf8_lossy(&bytes[p..p + m_len]).to_string());
                }
            }
        }
        off = end;
    }

    let payload = WasmScenePayload {
        mesh_count: meshes.len(),
        total_vertices,
        total_triangles,
        morph_names,
        meshes,
    };

    serde_json::to_string(&payload).map_err(|e| e.to_string())
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn parse_vlad_to_json(bytes: &[u8]) -> Result<String, JsValue> {
    parse_vlad_bytes_to_json(bytes).map_err(|e| JsValue::from_str(&e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hcs_core::Mesh;
    use hcs_io::{write_vlad, VladDocument};

    #[test]
    fn wasm_bridge_parses_vlad_bytes() {
        let mut mesh = Mesh::uv_sphere(0.3, 12, 8);
        mesh.name = "Face_Head".to_string();
        let doc = VladDocument {
            manifest: None,
            meshes: vec![mesh],
            morphs: vec![],
            textures: vec![],
        };
        let tmp = std::env::temp_dir().join("hcs_wasm_test.vlad");
        write_vlad(&tmp, &doc).expect("write vlad");
        let buf = std::fs::read(&tmp).expect("read vlad");
        let _ = std::fs::remove_file(&tmp);

        let json = parse_vlad_bytes_to_json(&buf).expect("parse vlad");
        let parsed: WasmScenePayload = serde_json::from_str(&json).expect("valid json");
        assert_eq!(parsed.mesh_count, 1);
        assert_eq!(parsed.meshes[0].shader_mode, "FaceSdf");
        assert!(parsed.total_triangles > 0);
    }
}
