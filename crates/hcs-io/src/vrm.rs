use crate::glb::GlbError;
use hcs_core::{auto_skin_mesh, Mesh, Skeleton};
use serde_json::{json, Map, Value};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Exports one or more `Mesh`es into a valid, **auto-rigged** binary VRM 1.0 (`.vrm`) container
/// with a 21-bone Genshin/VRM humanoid skeleton (17 VRM humanoid bones + 4 twist bones),
/// automatic capsule-distance `JOINTS_0`/`WEIGHTS_0` skinning, `VRMC_vrm.humanoid.humanBones`,
/// and `VRMC_materials_mtoon` anime cel shading.
pub fn write_vrm1(
    path: impl AsRef<Path>,
    character_name: &str,
    meshes: &[Mesh],
) -> Result<(), GlbError> {
    if meshes.is_empty() {
        return Err(GlbError::Empty);
    }

    // Measure character height from combined mesh bounds for real-scale skeleton placement
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for m in meshes {
        let (lo, hi) = m.bounds();
        min_y = min_y.min(lo.y);
        max_y = max_y.max(hi.y);
    }
    let height_m = if max_y > min_y { (max_y - min_y).max(0.5) } else { 1.68 };
    let skeleton = Skeleton::genshin_humanoid(height_m);

    let mut bin = Vec::<u8>::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut gltf_meshes = Vec::new();
    let mut nodes = Vec::new();
    let mut materials = Vec::new();

    // 1. Add mesh nodes (indices 0..meshes.len()), each bound to skin 0
    for (mesh_idx, mesh) in meshes.iter().enumerate() {
        let vcount = mesh.vertices.len();
        let icount = mesh.indices.len();
        let skin_weights = auto_skin_mesh(mesh, &skeleton);

        // POSITION
        pad4(&mut bin, 0);
        let pos_off = bin.len();
        let (min_p, max_p) = mesh.bounds();
        for v in &mesh.vertices {
            bin.extend_from_slice(bytemuck::cast_slice(&v.position));
        }
        let pos_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": pos_off,
            "byteLength": bin.len() - pos_off,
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

        // NORMAL
        pad4(&mut bin, 0);
        let nrm_off = bin.len();
        for v in &mesh.vertices {
            bin.extend_from_slice(bytemuck::cast_slice(&v.normal));
        }
        let nrm_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": nrm_off,
            "byteLength": bin.len() - nrm_off,
            "target": 34962
        }));
        let nrm_acc = accessors.len();
        accessors.push(json!({
            "bufferView": nrm_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC3"
        }));

        // TEXCOORD_0
        pad4(&mut bin, 0);
        let uv_off = bin.len();
        for v in &mesh.vertices {
            bin.extend_from_slice(bytemuck::cast_slice(&v.uv));
        }
        let uv_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": uv_off,
            "byteLength": bin.len() - uv_off,
            "target": 34962
        }));
        let uv_acc = accessors.len();
        accessors.push(json!({
            "bufferView": uv_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC2"
        }));

        // JOINTS_0 (UNSIGNED_SHORT VEC4)
        pad4(&mut bin, 0);
        let jnt_off = bin.len();
        for sw in &skin_weights {
            bin.extend_from_slice(bytemuck::cast_slice(&sw.joints));
        }
        let jnt_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": jnt_off,
            "byteLength": bin.len() - jnt_off,
            "target": 34962
        }));
        let jnt_acc = accessors.len();
        accessors.push(json!({
            "bufferView": jnt_bv,
            "componentType": 5123,
            "count": vcount,
            "type": "VEC4"
        }));

        // WEIGHTS_0 (FLOAT VEC4)
        pad4(&mut bin, 0);
        let wgt_off = bin.len();
        for sw in &skin_weights {
            bin.extend_from_slice(bytemuck::cast_slice(&sw.weights));
        }
        let wgt_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": wgt_off,
            "byteLength": bin.len() - wgt_off,
            "target": 34962
        }));
        let wgt_acc = accessors.len();
        accessors.push(json!({
            "bufferView": wgt_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC4"
        }));

        // INDICES
        pad4(&mut bin, 0);
        let idx_off = bin.len();
        bin.extend_from_slice(bytemuck::cast_slice(&mesh.indices));
        let idx_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": idx_off,
            "byteLength": bin.len() - idx_off,
            "target": 34963
        }));
        let idx_acc = accessors.len();
        accessors.push(json!({
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": icount,
            "type": "SCALAR"
        }));

        // MToon 1.0 anime material per mesh
        let mat_idx = materials.len();
        materials.push(json!({
            "name": format!("{}_MToon", mesh.name),
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0
            },
            "extensions": {
                "KHR_materials_unlit": {},
                "VRMC_materials_mtoon": {
                    "specVersion": "1.0",
                    "transparentWithZWrite": false,
                    "renderQueueOffsetNumber": 0,
                    "shadeColorFactor": [0.76, 0.62, 0.68],
                    "shadingShiftFactor": -0.05,
                    "shadingToonyFactor": 0.90,
                    "giEqualizationFactor": 0.9,
                    "outlineWidthMode": "worldCoordinates",
                    "outlineWidthFactor": 0.002,
                    "outlineColorFactor": [0.16, 0.10, 0.13]
                }
            }
        }));

        gltf_meshes.push(json!({
            "name": mesh.name,
            "primitives": [{
                "attributes": {
                    "POSITION": pos_acc,
                    "NORMAL": nrm_acc,
                    "TEXCOORD_0": uv_acc,
                    "JOINTS_0": jnt_acc,
                    "WEIGHTS_0": wgt_acc
                },
                "indices": idx_acc,
                "material": mat_idx,
                "mode": 4
            }]
        }));
        nodes.push(json!({
            "name": mesh.name,
            "mesh": mesh_idx,
            "skin": 0
        }));
    }

    // 2. Append 21 skeleton joint nodes and build VRMC_vrm.humanoid.humanBones
    let joint_node_base = nodes.len();
    let mut joint_node_indices = Vec::with_capacity(skeleton.bones.len());
    let mut human_bones = Map::<String, Value>::new();

    for (bi, bone) in skeleton.bones.iter().enumerate() {
        let node_idx = joint_node_base + bi;
        joint_node_indices.push(node_idx);

        let local_t = match bone.parent {
            Some(pi) => {
                let ph = skeleton.bones[pi].head;
                [bone.head[0] - ph[0], bone.head[1] - ph[1], bone.head[2] - ph[2]]
            }
            None => bone.head,
        };
        let children: Vec<usize> = skeleton
            .bones
            .iter()
            .enumerate()
            .filter(|(_, child)| child.parent == Some(bi))
            .map(|(ci, _)| joint_node_base + ci)
            .collect();

        let mut node_obj = Map::new();
        node_obj.insert("name".into(), json!(bone.name));
        node_obj.insert("translation".into(), json!(local_t));
        if !children.is_empty() {
            node_obj.insert("children".into(), json!(children));
        }
        nodes.push(Value::Object(node_obj));

        if let Some(vrm_key) = &bone.vrm_bone {
            human_bones.insert(vrm_key.clone(), json!({ "node": node_idx }));
        }
    }

    // 3. Inverse Bind Matrices accessor for skin 0
    pad4(&mut bin, 0);
    let ibm_off = bin.len();
    let ibms = skeleton.inverse_bind_matrices();
    for m in &ibms {
        bin.extend_from_slice(bytemuck::cast_slice(m));
    }
    let ibm_bv = buffer_views.len();
    buffer_views.push(json!({
        "buffer": 0,
        "byteOffset": ibm_off,
        "byteLength": bin.len() - ibm_off
    }));
    let ibm_acc = accessors.len();
    accessors.push(json!({
        "bufferView": ibm_bv,
        "componentType": 5126,
        "count": ibms.len(),
        "type": "MAT4"
    }));

    pad4(&mut bin, 0);

    // Scene root nodes: all mesh nodes + Hips root joint
    let mut scene_nodes: Vec<usize> = (0..meshes.len()).collect();
    scene_nodes.push(joint_node_base);

    let root = json!({
        "asset": {
            "version": "2.0",
            "generator": "hoyo-char-studio (VRM 1.0 Auto-Rigged)"
        },
        "extensionsUsed": [
            "KHR_materials_unlit",
            "VRMC_materials_mtoon",
            "VRMC_vrm"
        ],
        "extensions": {
            "VRMC_vrm": {
                "specVersion": "1.0",
                "meta": {
                    "name": character_name,
                    "version": "1.0",
                    "authors": ["hoyo-char-studio"],
                    "licenseUrl": "https://vrm.dev/licenses/1.0/"
                },
                "humanoid": {
                    "humanBones": human_bones
                }
            }
        },
        "scene": 0,
        "scenes": [{ "nodes": scene_nodes }],
        "nodes": nodes,
        "skins": [{
            "name": "HoYo_Humanoid_Rig",
            "skeleton": joint_node_base,
            "joints": joint_node_indices,
            "inverseBindMatrices": ibm_acc
        }],
        "meshes": gltf_meshes,
        "materials": materials,
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": buffer_views,
        "accessors": accessors
    });

    let mut json_bytes = serde_json::to_vec(&root)?;
    pad4(&mut json_bytes, b' ');

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();

    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(&0x46546C67u32.to_le_bytes())?; // "glTF"
    w.write_all(&2u32.to_le_bytes())?;          // version 2
    w.write_all(&(total_len as u32).to_le_bytes())?;
    w.write_all(&(json_bytes.len() as u32).to_le_bytes())?;
    w.write_all(&0x4E4F534Au32.to_le_bytes())?; // "JSON"
    w.write_all(&json_bytes)?;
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

    #[test]
    fn vrm1_export_contains_vrmc_vrm_and_mtoon_extensions() {
        let mut sphere = Mesh::uv_sphere(0.5, 10, 8);
        sphere.normalize_height(1.68);
        let tmp = std::env::temp_dir().join("hcs_test_export.vrm");
        write_vrm1(&tmp, "Shekaru_VRM", &[sphere]).unwrap();

        let bytes = std::fs::read(&tmp).unwrap();
        std::fs::remove_file(&tmp).ok();

        assert_eq!(&bytes[0..4], b"glTF");
        let json_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let json_str = std::str::from_utf8(&bytes[20..20 + json_len]).unwrap();
        assert!(json_str.contains("VRMC_vrm"));
        assert!(json_str.contains("VRMC_materials_mtoon"));
        assert!(json_str.contains("Shekaru_VRM"));
        assert!(json_str.contains("HoYo_Humanoid_Rig"));
        assert!(json_str.contains("JOINTS_0"));
        assert!(json_str.contains("WEIGHTS_0"));
        assert!(json_str.contains("humanBones"));
    }
}
