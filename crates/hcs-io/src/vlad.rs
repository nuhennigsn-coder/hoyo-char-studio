use hcs_core::{CharacterManifest, Mesh, MorphDelta, MorphTarget, Vertex};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use thiserror::Error;

pub const VLAD_MAGIC: &[u8; 4] = b"VLAD";
pub const VLAD_VERSION: u16 = 1;

pub const TAG_MFST: &[u8; 4] = b"MFST";
pub const TAG_MESH: &[u8; 4] = b"MESH";
pub const TAG_MRPH: &[u8; 4] = b"MRPH";
pub const TAG_TXTR: &[u8; 4] = b"TXTR";

#[derive(Debug, Error)]
pub enum VladError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid .vlad magic bytes (expected 'VLAD')")]
    InvalidMagic,
    #[error("unsupported .vlad version: {0}")]
    UnsupportedVersion(u16),
    #[error("invalid UTF-8 in .vlad chunk: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),
    #[error("manifest JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("corrupted .vlad chunk payload: {0}")]
    Corrupted(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VladTexture {
    pub name: String,
    pub role: String,
    pub mime: String,
    /// 0 = sRGB, 1 = Linear8, 2 = Linear16
    pub color_space: u8,
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug, Default)]
pub struct VladDocument {
    pub manifest: Option<CharacterManifest>,
    pub meshes: Vec<Mesh>,
    pub morphs: Vec<MorphTarget>,
    pub textures: Vec<VladTexture>,
}

/// Writes a `.vlad` v1 binary character container to disk.
pub fn write_vlad(path: impl AsRef<Path>, doc: &VladDocument) -> Result<(), VladError> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    let chunk_count = (if doc.manifest.is_some() { 1u32 } else { 0u32 })
        + doc.meshes.len() as u32
        + doc.morphs.len() as u32
        + doc.textures.len() as u32;

    // 16-byte header
    w.write_all(VLAD_MAGIC)?;
    w.write_all(&VLAD_VERSION.to_le_bytes())?;
    w.write_all(&0u16.to_le_bytes())?; // flags
    w.write_all(&chunk_count.to_le_bytes())?;
    w.write_all(&0u32.to_le_bytes())?; // reserved

    if let Some(manifest) = &doc.manifest {
        let json_bytes = serde_json::to_vec(manifest)?;
        write_chunk(&mut w, TAG_MFST, &json_bytes)?;
    }

    for mesh in &doc.meshes {
        let payload = encode_mesh_chunk(mesh);
        write_chunk(&mut w, TAG_MESH, &payload)?;
    }

    for morph in &doc.morphs {
        let payload = encode_morph_chunk(morph);
        write_chunk(&mut w, TAG_MRPH, &payload)?;
    }

    for tex in &doc.textures {
        let payload = encode_texture_chunk(tex);
        write_chunk(&mut w, TAG_TXTR, &payload)?;
    }

    w.flush()?;
    Ok(())
}

/// Reads a `.vlad` v1 binary character container from disk.
/// Unknown future chunks are safely skipped for forward compatibility.
pub fn read_vlad(path: impl AsRef<Path>) -> Result<VladDocument, VladError> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != VLAD_MAGIC {
        return Err(VladError::InvalidMagic);
    }

    let version = read_u16(&mut r)?;
    if version != VLAD_VERSION {
        return Err(VladError::UnsupportedVersion(version));
    }

    let _flags = read_u16(&mut r)?;
    let chunk_count = read_u32(&mut r)?;
    let _reserved = read_u32(&mut r)?;

    let mut manifest = None;
    let mut meshes = Vec::new();
    let mut morphs = Vec::new();
    let mut textures = Vec::new();

    for _ in 0..chunk_count {
        let mut tag = [0u8; 4];
        r.read_exact(&mut tag)?;
        let len = read_u32(&mut r)? as usize;

        let mut payload = vec![0u8; len];
        r.read_exact(&mut payload)?;

        match &tag {
            TAG_MFST => {
                manifest = Some(serde_json::from_slice(&payload)?);
            }
            TAG_MESH => {
                meshes.push(decode_mesh_chunk(&payload)?);
            }
            TAG_MRPH => {
                morphs.push(decode_morph_chunk(&payload)?);
            }
            TAG_TXTR => {
                textures.push(decode_texture_chunk(&payload)?);
            }
            _ => {
                // Forward-compatible: skip unknown chunks (RIGP, QAMT, etc.)
            }
        }
    }

    Ok(VladDocument {
        manifest,
        meshes,
        morphs,
        textures,
    })
}

fn encode_morph_chunk(morph: &MorphTarget) -> Vec<u8> {
    let mesh_b = morph.mesh_name.as_bytes();
    let name_b = morph.name.as_bytes();
    let mut buf = Vec::with_capacity(16 + mesh_b.len() + name_b.len() + morph.deltas.len() * 16);
    buf.extend_from_slice(&(mesh_b.len() as u32).to_le_bytes());
    buf.extend_from_slice(mesh_b);
    buf.extend_from_slice(&(name_b.len() as u32).to_le_bytes());
    buf.extend_from_slice(name_b);
    buf.extend_from_slice(&morph.weight.to_le_bytes());
    buf.extend_from_slice(&(morph.deltas.len() as u32).to_le_bytes());
    for d in &morph.deltas {
        buf.extend_from_slice(&d.vertex_index.to_le_bytes());
        buf.extend_from_slice(&d.delta_pos[0].to_le_bytes());
        buf.extend_from_slice(&d.delta_pos[1].to_le_bytes());
        buf.extend_from_slice(&d.delta_pos[2].to_le_bytes());
    }
    buf
}

fn decode_morph_chunk(payload: &[u8]) -> Result<MorphTarget, VladError> {
    let mut cursor = payload;
    let mesh_len = take_u32(&mut cursor)? as usize;
    let mesh_name = String::from_utf8(take_bytes(&mut cursor, mesh_len)?.to_vec())?;
    let name_len = take_u32(&mut cursor)? as usize;
    let name = String::from_utf8(take_bytes(&mut cursor, name_len)?.to_vec())?;
    let wb = take_bytes(&mut cursor, 4)?;
    let weight = f32::from_le_bytes([wb[0], wb[1], wb[2], wb[3]]);
    let delta_count = take_u32(&mut cursor)? as usize;
    let mut deltas = Vec::with_capacity(delta_count);
    for _ in 0..delta_count {
        let vertex_index = take_u32(&mut cursor)?;
        let db = take_bytes(&mut cursor, 12)?;
        let dx = f32::from_le_bytes([db[0], db[1], db[2], db[3]]);
        let dy = f32::from_le_bytes([db[4], db[5], db[6], db[7]]);
        let dz = f32::from_le_bytes([db[8], db[9], db[10], db[11]]);
        deltas.push(MorphDelta {
            vertex_index,
            delta_pos: [dx, dy, dz],
        });
    }
    Ok(MorphTarget {
        mesh_name,
        name,
        weight,
        deltas,
    })
}

fn encode_texture_chunk(tex: &VladTexture) -> Vec<u8> {
    let name_b = tex.name.as_bytes();
    let role_b = tex.role.as_bytes();
    let mime_b = tex.mime.as_bytes();
    let mut buf = Vec::with_capacity(25 + name_b.len() + role_b.len() + mime_b.len() + tex.data.len());
    buf.extend_from_slice(&(name_b.len() as u32).to_le_bytes());
    buf.extend_from_slice(name_b);
    buf.extend_from_slice(&(role_b.len() as u32).to_le_bytes());
    buf.extend_from_slice(role_b);
    buf.extend_from_slice(&(mime_b.len() as u32).to_le_bytes());
    buf.extend_from_slice(mime_b);
    buf.push(tex.color_space);
    buf.extend_from_slice(&tex.width.to_le_bytes());
    buf.extend_from_slice(&tex.height.to_le_bytes());
    buf.extend_from_slice(&(tex.data.len() as u32).to_le_bytes());
    buf.extend_from_slice(&tex.data);
    buf
}

fn decode_texture_chunk(payload: &[u8]) -> Result<VladTexture, VladError> {
    let mut cursor = payload;
    let name_len = take_u32(&mut cursor)? as usize;
    let name = String::from_utf8(take_bytes(&mut cursor, name_len)?.to_vec())?;
    let role_len = take_u32(&mut cursor)? as usize;
    let role = String::from_utf8(take_bytes(&mut cursor, role_len)?.to_vec())?;
    let mime_len = take_u32(&mut cursor)? as usize;
    let mime = String::from_utf8(take_bytes(&mut cursor, mime_len)?.to_vec())?;
    let color_space = take_bytes(&mut cursor, 1)?[0];
    let width = take_u32(&mut cursor)?;
    let height = take_u32(&mut cursor)?;
    let data_len = take_u32(&mut cursor)? as usize;
    let data = take_bytes(&mut cursor, data_len)?.to_vec();
    Ok(VladTexture {
        name,
        role,
        mime,
        color_space,
        width,
        height,
        data,
    })
}

fn write_chunk(w: &mut impl Write, tag: &[u8; 4], payload: &[u8]) -> Result<(), VladError> {
    w.write_all(tag)?;
    let len = u32::try_from(payload.len())
        .map_err(|_| VladError::Corrupted("chunk exceeds 4 GiB".into()))?;
    w.write_all(&len.to_le_bytes())?;
    w.write_all(payload)?;
    Ok(())
}

fn encode_mesh_chunk(mesh: &Mesh) -> Vec<u8> {
    let name_bytes = mesh.name.as_bytes();
    let vert_bytes = bytemuck::cast_slice::<Vertex, u8>(&mesh.vertices);
    let idx_bytes = bytemuck::cast_slice::<u32, u8>(&mesh.indices);

    let mut buf = Vec::with_capacity(12 + name_bytes.len() + vert_bytes.len() + idx_bytes.len());
    buf.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(name_bytes);
    buf.extend_from_slice(&(mesh.vertices.len() as u32).to_le_bytes());
    buf.extend_from_slice(vert_bytes);
    buf.extend_from_slice(&(mesh.indices.len() as u32).to_le_bytes());
    buf.extend_from_slice(idx_bytes);
    buf
}

fn decode_mesh_chunk(payload: &[u8]) -> Result<Mesh, VladError> {
    let mut cursor = payload;

    let name_len = take_u32(&mut cursor)? as usize;
    let name_bytes = take_bytes(&mut cursor, name_len)?;
    let name = String::from_utf8(name_bytes.to_vec())?;

    let vertex_count = take_u32(&mut cursor)? as usize;
    let vert_byte_len = vertex_count
        .checked_mul(std::mem::size_of::<Vertex>())
        .ok_or_else(|| VladError::Corrupted("vertex count overflow".into()))?;
    let vert_bytes = take_bytes(&mut cursor, vert_byte_len)?;

    let mut vertices = vec![bytemuck::Zeroable::zeroed(); vertex_count];
    bytemuck::cast_slice_mut::<Vertex, u8>(&mut vertices).copy_from_slice(vert_bytes);

    let index_count = take_u32(&mut cursor)? as usize;
    let idx_byte_len = index_count
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| VladError::Corrupted("index count overflow".into()))?;
    let idx_bytes = take_bytes(&mut cursor, idx_byte_len)?;

    let mut indices = vec![0u32; index_count];
    bytemuck::cast_slice_mut::<u32, u8>(&mut indices).copy_from_slice(idx_bytes);

    Ok(Mesh {
        name,
        vertices,
        indices,
    })
}

fn read_u16(r: &mut impl Read) -> Result<u16, VladError> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32(r: &mut impl Read) -> Result<u32, VladError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn take_u32(slice: &mut &[u8]) -> Result<u32, VladError> {
    let b = take_bytes(slice, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn take_bytes<'a>(slice: &mut &'a [u8], len: usize) -> Result<&'a [u8], VladError> {
    if slice.len() < len {
        return Err(VladError::Corrupted(format!(
            "unexpected EOF: needed {len} bytes, had {}",
            slice.len()
        )));
    }
    let (head, tail) = slice.split_at(len);
    *slice = tail;
    Ok(head)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hcs_core::{Archetype, CharacterSlots, NprManifestConfig};

    #[test]
    fn vlad_roundtrip_preserves_manifest_and_smooth_normals() {
        let mut sphere = Mesh::uv_sphere(0.5, 16, 12);
        sphere.normalize_height(1.68);

        let manifest = CharacterManifest {
            schema_version: "0.1.0".into(),
            name: "Genshin_Test".into(),
            archetype: Archetype::MediumFemale,
            scale_meters: 1.68,
            slots: CharacterSlots::default(),
            mesh_textures: Default::default(),
            npr: NprManifestConfig::default(),
        };

        let tex = VladTexture {
            name: "Head_face_sdf".into(),
            role: "face_sdf".into(),
            mime: "image/x-portable-graymap".into(),
            color_space: 2,
            width: 16,
            height: 16,
            data: vec![0x50, 0x35, 0x0A],
        };

        let morph = MorphTarget::new(
            "uv_sphere",
            "Smile",
            vec![MorphDelta {
                vertex_index: 0,
                delta_pos: [0.0, 0.01, 0.005],
            }],
        );

        let doc = VladDocument {
            manifest: Some(manifest),
            meshes: vec![sphere.clone()],
            morphs: vec![morph.clone()],
            textures: vec![tex.clone()],
        };

        let tmp = std::env::temp_dir().join("hcs_test_roundtrip.vlad");
        write_vlad(&tmp, &doc).unwrap();
        let loaded = read_vlad(&tmp).unwrap();
        std::fs::remove_file(&tmp).ok();

        assert_eq!(loaded.manifest.as_ref().unwrap().name, "Genshin_Test");
        assert_eq!(loaded.meshes.len(), 1);
        assert_eq!(loaded.morphs.len(), 1);
        assert_eq!(loaded.morphs[0], morph);
        assert_eq!(loaded.textures.len(), 1);
        assert_eq!(loaded.textures[0], tex);
        assert_eq!(loaded.meshes[0].vertices.len(), sphere.vertices.len());
        assert_eq!(loaded.meshes[0].indices.len(), sphere.indices.len());
        assert_eq!(
            loaded.meshes[0].vertices[0].smooth_normal,
            sphere.vertices[0].smooth_normal
        );
    }
}
