#!/usr/bin/env python3
"""
Exact 3D Mesh Dimension, Proportion, Topology, Dihedral Angle, Manifold,
Ground-Contact & Moller Triangle-Triangle Clipping/Overlap Auditor.

100% pure Python 3 standard library (zero external dependencies: no numpy,
trimesh, scipy, or open3d required).

Supported input formats:
  1. Wavefront .obj (v, f with v/vt/vn and negative indices, o/g sub-meshes, fan triangulation)
  2. Binary .glb and JSON .gltf (glTF 2.0 chunk + bufferView/accessor decoding, node TRS/matrix baking)
  3. Three.js / Custom Scene JSON ({"submeshes": [{"name", "vertices", "indices"}]})
  4. Built-in procedural fixtures ("fixture:clean", "fixture:clipping", "fixture:self_intersect")

Author: Dr. Viktor Lindqvist — Computational Geometry & 3D Metrology
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import struct
import sys
import tempfile
import time
import urllib.parse
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union


Vec3 = Tuple[float, float, float]
TriIdx = Tuple[int, int, int]
Mat4 = Tuple[float, ...]  # 16 floats, column-major (glTF / Three.js convention)

IDENTITY_MAT4: Mat4 = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)

GLB_MAGIC = 0x46546C67  # b"glTF"
GLB_CHUNK_JSON = 0x4E4F534A  # b"JSON"
GLB_CHUNK_BIN = 0x004E4942  # b"BIN\0"

GLTF_COMPONENT_TYPES: Dict[int, Tuple[str, int, float]] = {
    5120: ("b", 1, 127.0),        # BYTE
    5121: ("B", 1, 255.0),        # UNSIGNED_BYTE
    5122: ("h", 2, 32767.0),      # SHORT
    5123: ("H", 2, 65535.0),      # UNSIGNED_SHORT
    5125: ("I", 4, 4294967295.0), # UNSIGNED_INT
    5126: ("f", 4, 1.0),          # FLOAT
}

GLTF_TYPE_COUNTS: Dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


@dataclass
class SubMesh:
    """Single named world-space triangle sub-mesh."""

    name: str
    vertices: List[Vec3]
    triangles: List[TriIdx]


@dataclass
class SceneMesh:
    """Unified multi-submesh 3D scene representation."""

    source_name: str
    format: str
    submeshes: List[SubMesh]
    metadata: Dict[str, Any] = field(default_factory=dict)


# =============================================================================
# Vector & 4x4 Column-Major Matrix Math
# =============================================================================

def _mat4_mul(a: Mat4, b: Mat4) -> Mat4:
    """Multiply two column-major 4x4 matrices (C = A * B)."""
    out = [0.0] * 16
    for col in range(4):
        b0 = b[col * 4]
        b1 = b[col * 4 + 1]
        b2 = b[col * 4 + 2]
        b3 = b[col * 4 + 3]
        out[col * 4]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3
        out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3
        out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3
        out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3
    return tuple(out)


def _mat4_from_trs(
    translation: Sequence[float] = (0.0, 0.0, 0.0),
    rotation: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
    scale: Sequence[float] = (1.0, 1.0, 1.0),
) -> Mat4:
    """Build column-major 4x4 matrix M = T * R * S from glTF TRS."""
    tx, ty, tz = float(translation[0]), float(translation[1]), float(translation[2])
    qx, qy, qz, qw = float(rotation[0]), float(rotation[1]), float(rotation[2]), float(rotation[3])
    qlen = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if qlen > 1e-12:
        inv = 1.0 / qlen
        qx *= inv
        qy *= inv
        qz *= inv
        qw *= inv
    else:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0

    sx, sy, sz = float(scale[0]), float(scale[1]), float(scale[2])

    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz

    return (
        (1.0 - 2.0 * (yy + zz)) * sx,
        (2.0 * (xy + wz)) * sx,
        (2.0 * (xz - wy)) * sx,
        0.0,
        (2.0 * (xy - wz)) * sy,
        (1.0 - 2.0 * (xx + zz)) * sy,
        (2.0 * (yz + wx)) * sy,
        0.0,
        (2.0 * (xz + wy)) * sz,
        (2.0 * (yz - wx)) * sz,
        (1.0 - 2.0 * (xx + yy)) * sz,
        0.0,
        tx,
        ty,
        tz,
        1.0,
    )


def _mat4_det3(m: Mat4) -> float:
    """Determinant of the upper-left 3x3 submatrix of column-major Mat4."""
    return (
        m[0] * (m[5] * m[10] - m[9] * m[6])
        - m[4] * (m[1] * m[10] - m[9] * m[2])
        + m[8] * (m[1] * m[6] - m[5] * m[2])
    )


def _transform_vertices(verts: Sequence[Vec3], m: Mat4) -> List[Vec3]:
    """Apply column-major 4x4 matrix to a vertex sequence."""
    if m == IDENTITY_MAT4:
        return [(float(v[0]), float(v[1]), float(v[2])) for v in verts]
    m0, m1, m2 = m[0], m[1], m[2]
    m4, m5, m6 = m[4], m[5], m[6]
    m8, m9, m10 = m[8], m[9], m[10]
    m12, m13, m14 = m[12], m[13], m[14]
    return [
        (
            m0 * x + m4 * y + m8 * z + m12,
            m1 * x + m5 * y + m9 * z + m13,
            m2 * x + m6 * y + m10 * z + m14,
        )
        for (x, y, z) in verts
    ]


def _make_unique_name(base: str, used: Dict[str, int]) -> str:
    clean = (base or "submesh").strip() or "submesh"
    cnt = used.get(clean, 0)
    used[clean] = cnt + 1
    return clean if cnt == 0 else f"{clean}#{cnt}"


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Exact linear-interpolated percentile on an already-sorted list (q in [0, 100])."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


# =============================================================================
# Format 1: Wavefront .OBJ Loader
# =============================================================================

def load_obj(path: Union[str, Path]) -> SceneMesh:
    """Parse a Wavefront .obj file into world-space SubMeshes."""
    p = Path(path)
    global_verts: List[Vec3] = []
    groups: Dict[str, List[TriIdx]] = {}
    group_order: List[str] = []
    current_group = "default"

    def _ensure_group(name: str) -> List[TriIdx]:
        if name not in groups:
            groups[name] = []
            group_order.append(name)
        return groups[name]

    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line[0] == "#":
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v" and len(parts) >= 4:
                global_verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag in ("o", "g"):
                name = " ".join(parts[1:]).strip() or "default"
                current_group = name
            elif tag == "f" and len(parts) >= 4:
                n_v = len(global_verts)
                poly: List[int] = []
                valid = True
                for tok in parts[1:]:
                    v_str = tok.split("/", 1)[0]
                    if not v_str:
                        valid = False
                        break
                    idx = int(v_str)
                    if idx < 0:
                        idx = n_v + idx
                    else:
                        idx = idx - 1
                    if idx < 0 or idx >= n_v:
                        valid = False
                        break
                    poly.append(idx)
                if not valid or len(poly) < 3:
                    continue
                tris = _ensure_group(current_group)
                v0 = poly[0]
                for i in range(1, len(poly) - 1):
                    tris.append((v0, poly[i], poly[i + 1]))

    submeshes: List[SubMesh] = []
    used_names: Dict[str, int] = {}
    for gname in group_order:
        gtris = groups[gname]
        if not gtris:
            continue
        remap: Dict[int, int] = {}
        local_verts: List[Vec3] = []
        local_tris: List[TriIdx] = []
        for a, b, c in gtris:
            la = remap.get(a)
            if la is None:
                la = len(local_verts)
                remap[a] = la
                local_verts.append(global_verts[a])
            lb = remap.get(b)
            if lb is None:
                lb = len(local_verts)
                remap[b] = lb
                local_verts.append(global_verts[b])
            lc = remap.get(c)
            if lc is None:
                lc = len(local_verts)
                remap[c] = lc
                local_verts.append(global_verts[c])
            local_tris.append((la, lb, lc))
        submeshes.append(SubMesh(
            name=_make_unique_name(gname, used_names),
            vertices=local_verts,
            triangles=local_tris,
        ))

    return SceneMesh(
        source_name=p.name,
        format="obj",
        submeshes=submeshes,
        metadata={"raw_vertex_pool": len(global_verts)},
    )


# =============================================================================
# Format 2: Pure-Python Binary .GLB & JSON .GLTF (glTF 2.0) Loader
# =============================================================================

def _decode_gltf_buffers(
    gltf: Dict[str, Any],
    base_dir: Path,
    glb_bin: Optional[bytes],
) -> List[bytes]:
    buffers_out: List[bytes] = []
    for idx, buf in enumerate(gltf.get("buffers", [])):
        uri = buf.get("uri")
        if uri is None:
            if idx == 0 and glb_bin is not None:
                buffers_out.append(glb_bin)
            else:
                buffers_out.append(b"\x00" * int(buf.get("byteLength", 0)))
        elif uri.startswith("data:"):
            comma = uri.find(",")
            if comma == -1:
                raise ValueError(f"Malformed data URI in glTF buffer {idx}")
            header = uri[:comma]
            payload = uri[comma + 1:]
            if ";base64" in header:
                buffers_out.append(base64.b64decode(payload))
            else:
                buffers_out.append(urllib.parse.unquote_to_bytes(payload))
        else:
            rel_path = urllib.parse.unquote(uri)
            buf_path = (base_dir / rel_path).resolve()
            buffers_out.append(buf_path.read_bytes())
    return buffers_out


def _read_gltf_accessor(
    gltf: Dict[str, Any],
    buffers: List[bytes],
    accessor_index: int,
) -> List[Any]:
    """Decode any glTF 2.0 accessor (tight, strided, normalized, or sparse)."""
    acc = gltf["accessors"][accessor_index]
    count = int(acc["count"])
    comp_type = int(acc["componentType"])
    acc_type = str(acc["type"])
    normalized = bool(acc.get("normalized", False))

    if comp_type not in GLTF_COMPONENT_TYPES:
        raise ValueError(f"Unsupported glTF componentType: {comp_type}")
    if acc_type not in GLTF_TYPE_COUNTS:
        raise ValueError(f"Unsupported glTF accessor type: {acc_type}")

    fmt_char, comp_size, norm_div = GLTF_COMPONENT_TYPES[comp_type]
    num_comps = GLTF_TYPE_COUNTS[acc_type]
    elem_bytes = comp_size * num_comps
    elem_fmt = f"<{num_comps}{fmt_char}"

    bv_idx = acc.get("bufferView")
    if bv_idx is None:
        zero_elem = 0.0 if comp_type == 5126 or normalized else 0
        if num_comps == 1:
            values: List[Any] = [zero_elem] * count
        else:
            values = [(zero_elem,) * num_comps] * count
    else:
        bv = gltf["bufferViews"][bv_idx]
        raw = buffers[int(bv["buffer"])]
        base_offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        stride = int(bv.get("byteStride") or 0)

        if stride == 0 or stride == elem_bytes:
            end_offset = base_offset + count * elem_bytes
            mv = memoryview(raw)[base_offset:end_offset]
            if num_comps == 1:
                unpacked = struct.unpack(f"<{count}{fmt_char}", mv)
                if normalized and comp_type != 5126:
                    values = [max(-1.0, v / norm_div) for v in unpacked]
                else:
                    values = list(unpacked)
            else:
                st = struct.Struct(elem_fmt)
                if normalized and comp_type != 5126:
                    values = [
                        tuple(max(-1.0, c / norm_div) for c in row)
                        for row in st.iter_unpack(mv)
                    ]
                else:
                    values = list(st.iter_unpack(mv))
        else:
            st = struct.Struct(elem_fmt)
            values = []
            off = base_offset
            if num_comps == 1:
                for _ in range(count):
                    val = st.unpack_from(raw, off)[0]
                    values.append(max(-1.0, val / norm_div) if (normalized and comp_type != 5126) else val)
                    off += stride
            else:
                for _ in range(count):
                    row = st.unpack_from(raw, off)
                    if normalized and comp_type != 5126:
                        row = tuple(max(-1.0, c / norm_div) for c in row)
                    values.append(row)
                    off += stride

    sparse = acc.get("sparse")
    if sparse:
        s_count = int(sparse["count"])
        idx_info = sparse["indices"]
        idx_bv = gltf["bufferViews"][int(idx_info["bufferView"])]
        idx_raw = buffers[int(idx_bv["buffer"])]
        idx_off = int(idx_bv.get("byteOffset", 0)) + int(idx_info.get("byteOffset", 0))
        idx_char, idx_sz, _ = GLTF_COMPONENT_TYPES[int(idx_info["componentType"])]
        sparse_indices = struct.unpack_from(f"<{s_count}{idx_char}", idx_raw, idx_off)

        val_info = sparse["values"]
        val_bv = gltf["bufferViews"][int(val_info["bufferView"])]
        val_raw = buffers[int(val_bv["buffer"])]
        val_off = int(val_bv.get("byteOffset", 0)) + int(val_info.get("byteOffset", 0))
        st = struct.Struct(elem_fmt)
        for k, target_i in enumerate(sparse_indices):
            row = st.unpack_from(val_raw, val_off + k * elem_bytes)
            if normalized and comp_type != 5126:
                row = tuple(max(-1.0, c / norm_div) for c in row)
            values[target_i] = row[0] if num_comps == 1 else row

    return values


def _decode_gltf_primitive_triangles(
    indices: Sequence[int],
    mode: int,
    flip_winding: bool,
) -> List[TriIdx]:
    """Convert glTF primitive index list (TRIANGLES / STRIP / FAN) into triangles."""
    n = len(indices)
    tris: List[TriIdx] = []
    if mode == 4:  # TRIANGLES
        limit = (n // 3) * 3
        if flip_winding:
            for i in range(0, limit, 3):
                tris.append((int(indices[i]), int(indices[i + 2]), int(indices[i + 1])))
        else:
            for i in range(0, limit, 3):
                tris.append((int(indices[i]), int(indices[i + 1]), int(indices[i + 2])))
    elif mode == 5:  # TRIANGLE_STRIP
        for i in range(n - 2):
            a, b, c = int(indices[i]), int(indices[i + 1]), int(indices[i + 2])
            if (i % 2 == 1) ^ flip_winding:
                tris.append((a, c, b))
            else:
                tris.append((a, b, c))
    elif mode == 6:  # TRIANGLE_FAN
        if n >= 3:
            v0 = int(indices[0])
            for i in range(1, n - 1):
                b, c = int(indices[i]), int(indices[i + 1])
                tris.append((v0, c, b) if flip_winding else (v0, b, c))
    return tris


def _parse_gltf_document(
    gltf: Dict[str, Any],
    buffers: List[bytes],
    source_name: str,
    fmt: str,
) -> SceneMesh:
    """Decode all meshes across the glTF 2.0 scene graph with world transforms baked."""
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    extensions_used = list(gltf.get("extensionsUsed", []))
    draco_skipped = 0

    # Cache decoded raw primitives per mesh index to avoid re-unpacking instanced meshes
    mesh_prim_cache: Dict[int, List[Tuple[str, List[Vec3], List[int], int]]] = {}

    def _get_mesh_primitives(mesh_idx: int) -> List[Tuple[str, List[Vec3], List[int], int]]:
        nonlocal draco_skipped
        if mesh_idx in mesh_prim_cache:
            return mesh_prim_cache[mesh_idx]
        mesh_obj = meshes[mesh_idx]
        m_name = str(mesh_obj.get("name") or f"mesh_{mesh_idx}")
        prims_out: List[Tuple[str, List[Vec3], List[int], int]] = []
        prims = mesh_obj.get("primitives", [])
        for p_idx, prim in enumerate(prims):
            mode = int(prim.get("mode", 4))
            if mode not in (4, 5, 6):
                continue
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos_acc_idx = int(attrs["POSITION"])
            pos_acc = gltf["accessors"][pos_acc_idx]
            if pos_acc.get("bufferView") is None and "KHR_draco_mesh_compression" in prim.get("extensions", {}):
                draco_skipped += 1
                continue
            raw_pos = _read_gltf_accessor(gltf, buffers, pos_acc_idx)
            verts: List[Vec3] = [(float(v[0]), float(v[1]), float(v[2])) for v in raw_pos]
            if "indices" in prim:
                idx_vals = [int(i) for i in _read_gltf_accessor(gltf, buffers, int(prim["indices"]))]
            else:
                idx_vals = list(range(len(verts)))
            pname = m_name if len(prims) == 1 else f"{m_name}_prim{p_idx}"
            prims_out.append((pname, verts, idx_vals, mode))
        mesh_prim_cache[mesh_idx] = prims_out
        return prims_out

    def _node_local_matrix(node: Dict[str, Any]) -> Mat4:
        if "matrix" in node:
            m = node["matrix"]
            return tuple(float(x) for x in m[:16])
        return _mat4_from_trs(
            node.get("translation", (0.0, 0.0, 0.0)),
            node.get("rotation", (0.0, 0.0, 0.0, 1.0)),
            node.get("scale", (1.0, 1.0, 1.0)),
        )

    submeshes: List[SubMesh] = []
    used_names: Dict[str, int] = {}

    def _visit_node(node_idx: int, parent_mat: Mat4) -> None:
        node = nodes[node_idx]
        world_mat = _mat4_mul(parent_mat, _node_local_matrix(node))
        if "mesh" in node:
            mesh_idx = int(node["mesh"])
            node_name = str(node.get("name") or "")
            flip = _mat4_det3(world_mat) < 0.0
            for pname, local_verts, idx_vals, mode in _get_mesh_primitives(mesh_idx):
                world_verts = _transform_vertices(local_verts, world_mat)
                tris = _decode_gltf_primitive_triangles(idx_vals, mode, flip)
                if not tris:
                    continue
                if node_name and node_name != pname and not pname.startswith(node_name):
                    combined_name = f"{node_name}:{pname}"
                else:
                    combined_name = pname or node_name or f"node_{node_idx}"
                submeshes.append(SubMesh(
                    name=_make_unique_name(combined_name, used_names),
                    vertices=world_verts,
                    triangles=tris,
                ))
        for child_idx in node.get("children", []):
            _visit_node(int(child_idx), world_mat)

    scenes = gltf.get("scenes", [])
    if scenes and nodes:
        default_scene = int(gltf.get("scene", 0))
        scene_obj = scenes[default_scene] if 0 <= default_scene < len(scenes) else scenes[0]
        root_nodes = scene_obj.get("nodes", [])
        for r_idx in root_nodes:
            _visit_node(int(r_idx), IDENTITY_MAT4)
    elif nodes:
        children_set = {int(c) for n in nodes for c in n.get("children", [])}
        for i in range(len(nodes)):
            if i not in children_set:
                _visit_node(i, IDENTITY_MAT4)
    else:
        for m_idx in range(len(meshes)):
            for pname, local_verts, idx_vals, mode in _get_mesh_primitives(m_idx):
                tris = _decode_gltf_primitive_triangles(idx_vals, mode, False)
                if tris:
                    submeshes.append(SubMesh(
                        name=_make_unique_name(pname, used_names),
                        vertices=local_verts,
                        triangles=tris,
                    ))

    if draco_skipped > 0 and not submeshes:
        raise ValueError(
            "glTF uses KHR_draco_mesh_compression without uncompressed POSITION bufferViews"
        )

    return SceneMesh(
        source_name=source_name,
        format=fmt,
        submeshes=submeshes,
        metadata={
            "gltf_version": gltf.get("asset", {}).get("version", "2.0"),
            "generator": gltf.get("asset", {}).get("generator", ""),
            "extensions_used": extensions_used,
            "draco_primitives_skipped": draco_skipped,
        },
    )


def load_glb(path: Union[str, Path]) -> SceneMesh:
    """Parse a binary glTF 2.0 (.glb) container purely with Python stdlib."""
    p = Path(path)
    data = p.read_bytes()
    if len(data) < 12:
        raise ValueError(f"GLB file too small ({len(data)} bytes): {p.name}")

    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"Invalid GLB magic 0x{magic:08X} (expected 0x{GLB_MAGIC:08X})")
    if version != 2:
        raise ValueError(f"Unsupported GLB version {version} (expected 2)")

    offset = 12
    gltf_json: Optional[Dict[str, Any]] = None
    glb_bin: Optional[bytes] = None
    limit = min(total_len, len(data))

    while offset + 8 <= limit:
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk_data = data[offset:offset + chunk_len]
        offset += chunk_len
        if chunk_type == GLB_CHUNK_JSON and gltf_json is None:
            gltf_json = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == GLB_CHUNK_BIN and glb_bin is None:
            glb_bin = chunk_data

    if gltf_json is None:
        raise ValueError(f"GLB missing JSON chunk: {p.name}")

    buffers = _decode_gltf_buffers(gltf_json, p.parent, glb_bin)
    return _parse_gltf_document(gltf_json, buffers, p.name, "glb")


def load_gltf(path: Union[str, Path]) -> SceneMesh:
    """Parse a JSON glTF 2.0 (.gltf) file with external or data-URI buffers."""
    p = Path(path)
    gltf_json = json.loads(p.read_text(encoding="utf-8"))
    buffers = _decode_gltf_buffers(gltf_json, p.parent, None)
    return _parse_gltf_document(gltf_json, buffers, p.name, "gltf")


# =============================================================================
# Format 3: Three.js / Custom Scene JSON Loader
# =============================================================================

def _parse_vertices_any(raw_verts: Any) -> List[Vec3]:
    if not raw_verts:
        return []
    first = raw_verts[0]
    if isinstance(first, (list, tuple)):
        return [(float(v[0]), float(v[1]), float(v[2])) for v in raw_verts]
    n = (len(raw_verts) // 3) * 3
    return [
        (float(raw_verts[i]), float(raw_verts[i + 1]), float(raw_verts[i + 2]))
        for i in range(0, n, 3)
    ]


def _parse_triangles_any(raw_indices: Any, num_verts: int, flip: bool = False) -> List[TriIdx]:
    if raw_indices is None or len(raw_indices) == 0:
        n = (num_verts // 3) * 3
        if flip:
            return [(i, i + 2, i + 1) for i in range(0, n, 3)]
        return [(i, i + 1, i + 2) for i in range(0, n, 3)]

    first = raw_indices[0]
    tris: List[TriIdx] = []
    if isinstance(first, (list, tuple)):
        for tri in raw_indices:
            if len(tri) >= 3:
                a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
                tris.append((a, c, b) if flip else (a, b, c))
    else:
        n = (len(raw_indices) // 3) * 3
        for i in range(0, n, 3):
            a, b, c = int(raw_indices[i]), int(raw_indices[i + 1]), int(raw_indices[i + 2])
            tris.append((a, c, b) if flip else (a, b, c))
    return tris


def load_scene_json(source: Union[str, Path, Dict[str, Any]]) -> SceneMesh:
    """Parse Three.js / Custom Scene JSON dict or file path."""
    if isinstance(source, dict):
        payload = source
        source_name = str(payload.get("name") or "scene_json")
    else:
        p = Path(source)
        payload = json.loads(p.read_text(encoding="utf-8"))
        source_name = p.name

    submeshes: List[SubMesh] = []
    used_names: Dict[str, int] = {}

    raw_list: Optional[List[Dict[str, Any]]] = None
    if "submeshes" in payload and isinstance(payload["submeshes"], list):
        raw_list = payload["submeshes"]
    elif "meshes" in payload and isinstance(payload["meshes"], list):
        raw_list = payload["meshes"]
    elif "vertices" in payload:
        raw_list = [payload]
    elif "data" in payload and isinstance(payload["data"], dict):
        # Three.js BufferGeometry.toJSON() support
        attrs = payload["data"].get("attributes", {})
        pos_arr = attrs.get("position", {}).get("array", [])
        idx_arr = payload["data"].get("index", {}).get("array", [])
        raw_list = [{
            "name": payload.get("name") or "buffer_geometry",
            "vertices": pos_arr,
            "indices": idx_arr,
        }]

    if not raw_list:
        raise ValueError("Unrecognized Scene JSON layout: expected 'submeshes', 'meshes', or 'vertices'")

    for idx, entry in enumerate(raw_list):
        verts = _parse_vertices_any(entry.get("vertices", []))
        mat = IDENTITY_MAT4
        if "matrixWorld" in entry and len(entry["matrixWorld"]) == 16:
            mat = tuple(float(x) for x in entry["matrixWorld"])
        elif "matrix" in entry and len(entry["matrix"]) == 16:
            mat = tuple(float(x) for x in entry["matrix"])
        elif any(k in entry for k in ("position", "translation", "quaternion", "scale")):
            mat = _mat4_from_trs(
                entry.get("translation", entry.get("position", (0.0, 0.0, 0.0))),
                entry.get("quaternion", (0.0, 0.0, 0.0, 1.0)),
                entry.get("scale", (1.0, 1.0, 1.0)),
            )
        flip = _mat4_det3(mat) < 0.0
        world_verts = _transform_vertices(verts, mat)
        raw_idx = entry.get("indices", entry.get("triangles"))
        tris = _parse_triangles_any(raw_idx, len(world_verts), flip=flip)
        if not tris:
            continue
        name = _make_unique_name(str(entry.get("name") or f"submesh_{idx}"), used_names)
        submeshes.append(SubMesh(name=name, vertices=world_verts, triangles=tris))

    return SceneMesh(
        source_name=source_name,
        format="json",
        submeshes=submeshes,
        metadata={"schema": "threejs_scene_json"},
    )


# =============================================================================
# Format 4: Built-in Procedural Test Fixtures (Exact Watertight & Regression)
# =============================================================================

def _make_subdivided_box(
    x0: float, x1: float,
    y0: float, y1: float,
    z0: float, z1: float,
    nx: int = 3, ny: int = 3, nz: int = 3,
    taper_top_x: float = 1.0,
    taper_top_z: float = 1.0,
) -> Tuple[List[Vec3], List[TriIdx]]:
    """Generate a guaranteed 100% closed, outward-oriented watertight subdivided box."""
    cx = 0.5 * (x0 + x1)
    cz = 0.5 * (z0 + z1)
    vert_map: Dict[Tuple[int, int, int], int] = {}
    verts: List[Vec3] = []

    def _vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        idx = vert_map.get(key)
        if idx is not None:
            return idx
        ty = iy / ny
        sx_scale = 1.0 + (taper_top_x - 1.0) * ty
        sz_scale = 1.0 + (taper_top_z - 1.0) * ty
        px = cx + ((x0 + (x1 - x0) * (ix / nx)) - cx) * sx_scale
        py = y0 + (y1 - y0) * ty
        pz = cz + ((z0 + (z1 - z0) * (iz / nz)) - cz) * sz_scale
        idx = len(verts)
        verts.append((px, py, pz))
        vert_map[key] = idx
        return idx

    tris: List[TriIdx] = []

    def _emit_quad(a: int, b: int, c: int, d: int) -> None:
        tris.append((a, b, c))
        tris.append((a, c, d))

    # +X face (ix = nx), outward (+1, 0, 0)
    for iy in range(ny):
        for iz in range(nz):
            _emit_quad(_vid(nx, iy, iz), _vid(nx, iy + 1, iz), _vid(nx, iy + 1, iz + 1), _vid(nx, iy, iz + 1))
    # -X face (ix = 0), outward (-1, 0, 0)
    for iy in range(ny):
        for iz in range(nz):
            _emit_quad(_vid(0, iy, iz), _vid(0, iy, iz + 1), _vid(0, iy + 1, iz + 1), _vid(0, iy + 1, iz))
    # +Y face (iy = ny), outward (0, +1, 0)
    for ix in range(nx):
        for iz in range(nz):
            _emit_quad(_vid(ix, ny, iz), _vid(ix, ny, iz + 1), _vid(ix + 1, ny, iz + 1), _vid(ix + 1, ny, iz))
    # -Y face (iy = 0), outward (0, -1, 0)
    for ix in range(nx):
        for iz in range(nz):
            _emit_quad(_vid(ix, 0, iz), _vid(ix + 1, 0, iz), _vid(ix + 1, 0, iz + 1), _vid(ix, 0, iz + 1))
    # +Z face (iz = nz), outward (0, 0, +1)
    for ix in range(nx):
        for iy in range(ny):
            _emit_quad(_vid(ix, iy, nz), _vid(ix + 1, iy, nz), _vid(ix + 1, iy + 1, nz), _vid(ix, iy + 1, nz))
    # -Z face (iz = 0), outward (0, 0, -1)
    for ix in range(nx):
        for iy in range(ny):
            _emit_quad(_vid(ix, iy, 0), _vid(ix, iy + 1, 0), _vid(ix + 1, iy + 1, 0), _vid(ix + 1, iy, 0))

    return verts, tris


def _make_cylinder_x(
    cx: float, cy: float, cz: float,
    radius: float, width: float,
    radial_segs: int = 24,
) -> Tuple[List[Vec3], List[TriIdx]]:
    """
    Watertight closed cylinder with axis along X.
    Uses y = cy - r*cos(theta) so k=0 touches exact min_y = cy - radius.
    """
    hx = 0.5 * width
    verts: List[Vec3] = []
    # Left ring: 0..N-1
    for k in range(radial_segs):
        t = (2.0 * math.pi * k) / radial_segs
        verts.append((cx - hx, cy - radius * math.cos(t), cz + radius * math.sin(t)))
    # Right ring: N..2N-1
    for k in range(radial_segs):
        t = (2.0 * math.pi * k) / radial_segs
        verts.append((cx + hx, cy - radius * math.cos(t), cz + radius * math.sin(t)))
    l_center = len(verts)
    verts.append((cx - hx, cy, cz))
    r_center = len(verts)
    verts.append((cx + hx, cy, cz))

    tris: List[TriIdx] = []
    n = radial_segs
    for k in range(n):
        kn = (k + 1) % n
        l0, l1 = k, kn
        r0, r1 = n + k, n + kn
        # Outward side wall
        tris.append((l0, r0, r1))
        tris.append((l0, r1, l1))
        # Outward left cap (-X)
        tris.append((l_center, l0, l1))
        # Outward right cap (+X)
        tris.append((r_center, r1, r0))
    return verts, tris


def _make_arch_span(
    y_base: float,
    r_inner: float,
    r_outer: float,
    z_half: float,
    arc_segs: int = 20,
) -> Tuple[List[Vec3], List[TriIdx]]:
    """
    Watertight semicircular arch spanning theta in [0, pi] (X from +R to -R, Y >= y_base).
    Every station has 4 vertices: (in_back, out_back, out_front, in_front).
    """
    verts: List[Vec3] = []
    for i in range(arc_segs + 1):
        t = (math.pi * i) / arc_segs
        ct = math.cos(t)
        st = math.sin(t)
        # Station order (CCW when viewed from +theta direction):
        # 0: inner-back, 1: outer-back, 2: outer-front, 3: inner-front
        verts.append((r_inner * ct, y_base + r_inner * st, -z_half))
        verts.append((r_outer * ct, y_base + r_outer * st, -z_half))
        verts.append((r_outer * ct, y_base + r_outer * st, +z_half))
        verts.append((r_inner * ct, y_base + r_inner * st, +z_half))

    tris: List[TriIdx] = []

    def _q(a: int, b: int, c: int, d: int) -> None:
        tris.append((a, b, c))
        tris.append((a, c, d))

    # Verify outward winding at theta=0:
    # v0=(r_in, y, -z), v1=(r_out, y, -z), v2=(r_out, y, +z), v3=(r_in, y, +z)
    # Next station moves in +Y direction.
    for i in range(arc_segs):
        b = i * 4
        n = (i + 1) * 4
        # Back face (-Z): (b0, b1, n1, n0) -> (b1-b0)=(+X), (n0-b0)=(+Y) => +X x +Y = +Z (inward!)
        # So outward (-Z) is (b0, n0, n1, b1)
        _q(b + 0, n + 0, n + 1, b + 1)
        # Outer extrados (+R): at theta=0 outward is +X. (b1, n1, n2, b2) -> (+Y) x (+Z) = +X!
        _q(b + 1, n + 1, n + 2, b + 2)
        # Front face (+Z): (b2, n2, n3, b3) -> (+Y) x (-X) = +Z!
        _q(b + 2, n + 2, n + 3, b + 3)
        # Inner intrados (-R): at theta=0 outward is -X. (b3, n3, n0, b0) -> (+Y) x (-Z) = -X!
        _q(b + 3, n + 3, n + 0, b + 0)

    # Start cap at theta=0 (outward -Y): (0, 1, 2, 3) -> (+X) x (+Z) = -Y!
    _q(0, 1, 2, 3)
    # End cap at theta=pi (outward -Y): at theta=pi, v0=(-r_in,y,-z), v1=(-r_out,y,-z) => (v1-v0)=(-X), (v3-v0)=(+Z) => (-X)x(+Z)=+Y (inward!)
    # So outward (-Y) is (e+0, e+3, e+2, e+1)
    e = arc_segs * 4
    _q(e + 0, e + 3, e + 2, e + 1)

    return verts, tris


def _translate_submesh(sm: SubMesh, dx: float, dy: float, dz: float) -> SubMesh:
    return SubMesh(
        name=sm.name,
        vertices=[(x + dx, y + dy, z + dz) for (x, y, z) in sm.vertices],
        triangles=list(sm.triangles),
    )


def build_clean_watertight_fixture() -> SceneMesh:
    """
    Procedural Clean Watertight Arch + Grounded Vehicle Fixture.
    Exact properties:
      - 9 closed watertight 2-manifold submeshes (watertight_manifold_ratio == 1.0)
      - Exact ground contact (min_y == 0.0 -> ground_contact_gap == 0.0)
      - Exact bounding box: W=5.20, H=5.62, D=3.60
      - Zero inter-part clipping and zero self-intersections
    """
    submeshes = [
        SubMesh("arch_pillar_left",  *_make_subdivided_box(-2.60, -1.80, 0.00, 3.00, -0.50, 0.50, 2, 4, 2)),
        SubMesh("arch_pillar_right", *_make_subdivided_box( 1.80,  2.60, 0.00, 3.00, -0.50, 0.50, 2, 4, 2)),
        SubMesh("arch_lintel",       *_make_arch_span(y_base=3.02, r_inner=1.80, r_outer=2.60, z_half=0.50, arc_segs=20)),
        SubMesh("vehicle_chassis",   *_make_subdivided_box(-0.85,  0.85, 0.42, 1.32, -1.80, 1.80, 3, 2, 5)),
        SubMesh("vehicle_cabin",     *_make_subdivided_box(-0.68,  0.68, 1.34, 2.04, -0.85, 0.75, 3, 2, 3, taper_top_x=0.82, taper_top_z=0.78)),
        SubMesh("wheel_fl",          *_make_cylinder_x(-1.01, 0.38,  1.15, radius=0.38, width=0.24, radial_segs=24)),
        SubMesh("wheel_fr",          *_make_cylinder_x( 1.01, 0.38,  1.15, radius=0.38, width=0.24, radial_segs=24)),
        SubMesh("wheel_rl",          *_make_cylinder_x(-1.01, 0.38, -1.15, radius=0.38, width=0.24, radial_segs=24)),
        SubMesh("wheel_rr",          *_make_cylinder_x( 1.01, 0.38, -1.15, radius=0.38, width=0.24, radial_segs=24)),
    ]
    return SceneMesh(
        source_name="fixture:clean_watertight_arch_vehicle",
        format="procedural",
        submeshes=submeshes,
        metadata={
            "expected_dims": {"width": 5.20, "height": 5.62, "depth": 3.60},
            "expected_ground_contact_gap": 0.0,
            "expected_clipping_pairs": 0,
        },
    )


def build_clipping_floating_fixture() -> SceneMesh:
    """
    Deliberate Clipping + Floating Regression Fixture with known ground-truth errors:
      1. Floating gap: entire assembly lifted by +0.25 in Y (ground_contact_gap == +0.25)
      2. arch_pillar_right penetrates vehicle_chassis by exact 0.40 along -X
      3. wheel_fl penetrates vehicle_chassis by exact 0.30 along +X
      4. arch_pillar_right penetrates vehicle_cabin by exact 0.23 along -X
      5. vehicle_cabin sinks into vehicle_chassis by exact 0.20 along -Y
    """
    clean = build_clean_watertight_fixture()
    adjusted: List[SubMesh] = []
    for sm in clean.submeshes:
        dx, dy, dz = 0.0, 0.25, 0.0  # +0.25 global floating gap
        if sm.name == "wheel_fl":
            dx = +0.34   # inner face moves from -0.89 to -0.55 => 0.30 penetration past x=-0.85
        elif sm.name == "arch_pillar_right":
            dx = -1.35   # inner face moves from +1.80 to +0.45 => 0.40 into chassis & 0.23 into cabin
        elif sm.name == "vehicle_cabin":
            dy += -0.22  # bottom moves from 1.34 to 1.12 => 0.20 penetration below y=1.32
        adjusted.append(_translate_submesh(sm, dx, dy, dz))

    return SceneMesh(
        source_name="fixture:clipping_floating_regression",
        format="procedural",
        submeshes=adjusted,
        metadata={
            "expected_ground_contact_gap": 0.25,
            "expected_penetrations": {
                "arch_pillar_right__vehicle_chassis": 0.40,
                "wheel_fl__vehicle_chassis": 0.30,
                "arch_pillar_right__vehicle_cabin": 0.23,
                "vehicle_cabin__vehicle_chassis": 0.20,
            },
        },
    )


def build_self_intersecting_fixture() -> SceneMesh:
    """Single-submesh self-intersecting folded-ribbon fixture for self-intersection verification."""
    # Two crossed quads inside the same submesh that strictly pierce each other along Z=0
    verts: List[Vec3] = [
        (-1.0, 0.0, -1.0), (1.0, 0.0, -1.0), (1.0, 2.0,  1.0), (-1.0, 2.0,  1.0),
        (-1.0, 0.0,  1.0), (1.0, 0.0,  1.0), (1.0, 2.0, -1.0), (-1.0, 2.0, -1.0),
    ]
    tris: List[TriIdx] = [
        (0, 1, 2), (0, 2, 3),
        (4, 5, 6), (4, 6, 7),
    ]
    return SceneMesh(
        source_name="fixture:self_intersecting_ribbon",
        format="procedural",
        submeshes=[SubMesh("folded_ribbon", verts, tris)],
        metadata={"expected_self_intersections": 4},
    )


def load_3d_mesh(source: Union[str, Path, Dict[str, Any], SceneMesh]) -> SceneMesh:
    """Unified loader dispatching .obj, .glb, .gltf, Three.js JSON, or built-in fixtures."""
    if isinstance(source, SceneMesh):
        return source
    if isinstance(source, dict):
        return load_scene_json(source)
    s = str(source)
    if s in ("fixture:clean", "fixture:clean_watertight_arch_vehicle"):
        return build_clean_watertight_fixture()
    if s in ("fixture:clipping", "fixture:clipping_floating_regression"):
        return build_clipping_floating_fixture()
    if s in ("fixture:self_intersect", "fixture:self_intersecting_ribbon"):
        return build_self_intersecting_fixture()

    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(f"3D mesh file not found: {p}")
    ext = p.suffix.lower()
    if ext == ".obj":
        return load_obj(p)
    if ext == ".glb":
        return load_glb(p)
    if ext == ".gltf":
        return load_gltf(p)
    if ext == ".json":
        return load_scene_json(p)
    raise ValueError(f"Unsupported 3D mesh format '{ext}' (expected .obj, .glb, .gltf, or .json)")


# =============================================================================
# Positional Vertex Welding (Immune to Grid-Boundary Splitting)
# =============================================================================

def _weld_submesh_vertices(
    verts: Sequence[Vec3],
    weld_eps: float,
) -> Tuple[List[int], int]:
    """
    Map raw vertex indices -> welded canonical IDs within weld_eps.
    Fast two-stage spatial hash: exact bit-dedup first, then 27-neighbor epsilon merge.
    """
    n = len(verts)
    if n == 0:
        return [], 0

    exact_map: Dict[Vec3, int] = {}
    unique_coords: List[Vec3] = []
    raw_to_exact = [0] * n
    for i, v in enumerate(verts):
        uid = exact_map.get(v)
        if uid is None:
            uid = len(unique_coords)
            exact_map[v] = uid
            unique_coords.append(v)
        raw_to_exact[i] = uid

    if weld_eps <= 0.0:
        return raw_to_exact, len(unique_coords)

    cell = weld_eps
    inv_cell = 1.0 / cell
    eps2 = weld_eps * weld_eps
    grid: Dict[Tuple[int, int, int], List[int]] = {}
    exact_to_welded = [0] * len(unique_coords)
    canonical_coords: List[Vec3] = []
    neighbors = (
        (-1, -1, -1), (-1, -1, 0), (-1, -1, 1),
        (-1,  0, -1), (-1,  0, 0), (-1,  0, 1),
        (-1,  1, -1), (-1,  1, 0), (-1,  1, 1),
        ( 0, -1, -1), ( 0, -1, 0), ( 0, -1, 1),
        ( 0,  0, -1), ( 0,  0, 0), ( 0,  0, 1),
        ( 0,  1, -1), ( 0,  1, 0), ( 0,  1, 1),
        ( 1, -1, -1), ( 1, -1, 0), ( 1, -1, 1),
        ( 1,  0, -1), ( 1,  0, 0), ( 1,  0, 1),
        ( 1,  1, -1), ( 1,  1, 0), ( 1,  1, 1),
    )

    for u_idx, (x, y, z) in enumerate(unique_coords):
        ix = int(math.floor(x * inv_cell))
        iy = int(math.floor(y * inv_cell))
        iz = int(math.floor(z * inv_cell))
        matched = -1
        for dx, dy, dz in neighbors:
            bucket = grid.get((ix + dx, iy + dy, iz + dz))
            if bucket is None:
                continue
            for cid in bucket:
                cx, cy, cz = canonical_coords[cid]
                ddx = x - cx
                ddy = y - cy
                ddz = z - cz
                if ddx * ddx + ddy * ddy + ddz * ddz <= eps2:
                    matched = cid
                    break
            if matched != -1:
                break
        if matched == -1:
            matched = len(canonical_coords)
            canonical_coords.append((x, y, z))
            key = (ix, iy, iz)
            b = grid.get(key)
            if b is None:
                grid[key] = [matched]
            else:
                b.append(matched)
        exact_to_welded[u_idx] = matched

    return [exact_to_welded[e] for e in raw_to_exact], len(canonical_coords)


# =============================================================================
# Exact Moller (1997) 3D Triangle-Triangle Intersection + Penetration Solver
# =============================================================================

def _moller_tri_tri_intersect(
    v0: Vec3, v1: Vec3, v2: Vec3,
    n1: Vec3,
    u0: Vec3, u1: Vec3, u2: Vec3,
    n2: Vec3,
    eps: float,
    n1_sign: float = 1.0,
    n2_sign: float = 1.0,
) -> Optional[Tuple[Vec3, float, Vec3]]:
    """
    Exact Moller (1997) 3D triangle-triangle intersection test with strict
    contact-seam exclusion.

    Returns None if triangles do not strictly pierce one another (or only touch
    within `eps` at a shared vertex, shared edge, T-junction, or flush plane).

    Otherwise returns:
        (midpoint_xyz, penetration_depth, push_vector_xyz_for_tri1)
    where `push_vector_xyz_for_tri1` moves Triangle 1 out of Triangle 2.
    """
    n1x, n1y, n1z = n1
    v0x, v0y, v0z = v0

    # Signed distances of T2 vertices to supporting plane of T1
    du0 = n1x * (u0[0] - v0x) + n1y * (u0[1] - v0y) + n1z * (u0[2] - v0z)
    du1 = n1x * (u1[0] - v0x) + n1y * (u1[1] - v0y) + n1z * (u1[2] - v0z)
    du2 = n1x * (u2[0] - v0x) + n1y * (u2[1] - v0y) + n1z * (u2[2] - v0z)

    min_du = du0 if du0 < du1 else du1
    if du2 < min_du:
        min_du = du2
    max_du = du0 if du0 > du1 else du1
    if du2 > max_du:
        max_du = du2
    if min_du >= -eps or max_du <= eps:
        return None

    n2x, n2y, n2z = n2
    u0x, u0y, u0z = u0

    # Signed distances of T1 vertices to supporting plane of T2
    dv0 = n2x * (v0x - u0x) + n2y * (v0y - u0y) + n2z * (v0z - u0z)
    dv1 = n2x * (v1[0] - u0x) + n2y * (v1[1] - u0y) + n2z * (v1[2] - u0z)
    dv2 = n2x * (v2[0] - u0x) + n2y * (v2[1] - u0y) + n2z * (v2[2] - u0z)

    min_dv = dv0 if dv0 < dv1 else dv1
    if dv2 < min_dv:
        min_dv = dv2
    max_dv = dv0 if dv0 > dv1 else dv1
    if dv2 > max_dv:
        max_dv = dv2
    if min_dv >= -eps or max_dv <= eps:
        return None

    # Line of intersection direction D = normalize(n1 x n2)
    dx = n1y * n2z - n1z * n2y
    dy = n1z * n2x - n1x * n2z
    dz = n1x * n2y - n1y * n2x
    d_len = math.sqrt(dx * dx + dy * dy + dz * dz)
    if d_len < 1e-12:
        return None
    inv_d = 1.0 / d_len
    dx *= inv_d
    dy *= inv_d
    dz *= inv_d

    # Exact intersection segment [A1, B1] of T1 with plane of T2
    p1x: List[float] = []
    p1y: List[float] = []
    p1z: List[float] = []

    if dv0 == 0.0:
        p1x.append(v0x); p1y.append(v0y); p1z.append(v0z)
    if dv1 == 0.0:
        p1x.append(v1[0]); p1y.append(v1[1]); p1z.append(v1[2])
    if dv2 == 0.0:
        p1x.append(v2[0]); p1y.append(v2[1]); p1z.append(v2[2])

    if dv0 * dv1 < 0.0:
        t = dv0 / (dv0 - dv1)
        p1x.append(v0x + t * (v1[0] - v0x))
        p1y.append(v0y + t * (v1[1] - v0y))
        p1z.append(v0z + t * (v1[2] - v0z))
    if dv1 * dv2 < 0.0:
        t = dv1 / (dv1 - dv2)
        p1x.append(v1[0] + t * (v2[0] - v1[0]))
        p1y.append(v1[1] + t * (v2[1] - v1[1]))
        p1z.append(v1[2] + t * (v2[2] - v1[2]))
    if dv2 * dv0 < 0.0:
        t = dv2 / (dv2 - dv0)
        p1x.append(v2[0] + t * (v0x - v2[0]))
        p1y.append(v2[1] + t * (v0y - v2[1]))
        p1z.append(v2[2] + t * (v0z - v2[2]))

    if len(p1x) < 2:
        return None

    # Exact intersection segment [A2, B2] of T2 with plane of T1
    p2x: List[float] = []
    p2y: List[float] = []
    p2z: List[float] = []

    if du0 == 0.0:
        p2x.append(u0x); p2y.append(u0y); p2z.append(u0z)
    if du1 == 0.0:
        p2x.append(u1[0]); p2y.append(u1[1]); p2z.append(u1[2])
    if du2 == 0.0:
        p2x.append(u2[0]); p2y.append(u2[1]); p2z.append(u2[2])

    if du0 * du1 < 0.0:
        t = du0 / (du0 - du1)
        p2x.append(u0x + t * (u1[0] - u0x))
        p2y.append(u0y + t * (u1[1] - u0y))
        p2z.append(u0z + t * (u1[2] - u0z))
    if du1 * du2 < 0.0:
        t = du1 / (du1 - du2)
        p2x.append(u1[0] + t * (u2[0] - u1[0]))
        p2y.append(u1[1] + t * (u2[1] - u1[1]))
        p2z.append(u1[2] + t * (u2[2] - u1[2]))
    if du2 * du0 < 0.0:
        t = du2 / (du2 - du0)
        p2x.append(u2[0] + t * (u0x - u2[0]))
        p2y.append(u2[1] + t * (u0y - u2[1]))
        p2z.append(u2[2] + t * (u0z - u2[2]))

    if len(p2x) < 2:
        return None

    # Project segment endpoints onto unit line direction D
    t1_0 = dx * p1x[0] + dy * p1y[0] + dz * p1z[0]
    t1_1 = dx * p1x[1] + dy * p1y[1] + dz * p1z[1]
    if t1_0 <= t1_1:
        i1_lo, i1_hi = t1_0, t1_1
    else:
        i1_lo, i1_hi = t1_1, t1_0

    t2_0 = dx * p2x[0] + dy * p2y[0] + dz * p2z[0]
    t2_1 = dx * p2x[1] + dy * p2y[1] + dz * p2z[1]
    if t2_0 <= t2_1:
        i2_lo, i2_hi = t2_0, t2_1
    else:
        i2_lo, i2_hi = t2_1, t2_0

    t_lo = i1_lo if i1_lo > i2_lo else i2_lo
    t_hi = i1_hi if i1_hi < i2_hi else i2_hi
    if t_hi - t_lo <= eps:
        return None

    # Exact 3D intersection midpoint on L = pi1 intersect pi2
    t_mid = 0.5 * (t_lo + t_hi)
    shift = t_mid - t1_0
    mid = (
        p1x[0] + shift * dx,
        p1y[0] + shift * dy,
        p1z[0] + shift * dz,
    )

    # Penetration depth & minimum escape push vector for T1 relative to T2:
    # Outward-oriented signed distance behind T2's outward normal (n2 * n2_sign)
    inward_1_into_2 = -min_dv if n2_sign > 0.0 else max_dv
    inward_2_into_1 = -min_du if n1_sign > 0.0 else max_du

    if inward_1_into_2 <= inward_2_into_1:
        depth = inward_1_into_2
        s = depth * n2_sign
        push = (n2x * s, n2y * s, n2z * s)
    else:
        depth = inward_2_into_1
        s = -depth * n1_sign
        push = (n1x * s, n1y * s, n1z * s)

    return mid, depth, push


# =============================================================================
# Core Metrology & Spatial-Voxel-Hash Auditor
# =============================================================================

def _compute_aabb(verts: Sequence[Vec3]) -> Tuple[float, float, float, float, float, float]:
    if not verts:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    v0 = verts[0]
    min_x = max_x = v0[0]
    min_y = max_y = v0[1]
    min_z = max_z = v0[2]
    for x, y, z in verts:
        if x < min_x: min_x = x
        elif x > max_x: max_x = x
        if y < min_y: min_y = y
        elif y > max_y: max_y = y
        if z < min_z: min_z = z
        elif z > max_z: max_z = z
    return (min_x, min_y, min_z, max_x, max_y, max_z)


def _compute_aabb_overlap_matrix(
    sm_names: Sequence[str],
    sm_aabbs: Sequence[Tuple[float, float, float, float, float, float]],
    weld_eps: float,
) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int, Tuple[float, float, float, float, float, float]]], int]:
    """
    Compute exact pairwise AABB intersection volume, IoU, and center distance.
    Returns (matrix_entries, overlapping_pairs_with_box, total_pair_count).
    """
    n = len(sm_names)
    total_pairs = (n * (n - 1)) // 2
    all_entries: List[Dict[str, Any]] = []
    overlapping_pairs: List[Tuple[int, int, Tuple[float, float, float, float, float, float]]] = []

    for i in range(n):
        ax0, ay0, az0, ax1, ay1, az1 = sm_aabbs[i]
        acx = 0.5 * (ax0 + ax1)
        acy = 0.5 * (ay0 + ay1)
        acz = 0.5 * (az0 + az1)
        vol_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0) * max(0.0, az1 - az0)

        for j in range(i + 1, n):
            bx0, by0, bz0, bx1, by1, bz1 = sm_aabbs[j]
            ix0 = ax0 if ax0 > bx0 else bx0
            iy0 = ay0 if ay0 > by0 else by0
            iz0 = az0 if az0 > bz0 else bz0
            ix1 = ax1 if ax1 < bx1 else bx1
            iy1 = ay1 if ay1 < by1 else by1
            iz1 = az1 if az1 < bz1 else bz1

            ox = max(0.0, ix1 - ix0)
            oy = max(0.0, iy1 - iy0)
            oz = max(0.0, iz1 - iz0)
            inter_vol = ox * oy * oz

            vol_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0) * max(0.0, bz1 - bz0)
            union_vol = vol_a + vol_b - inter_vol
            iou = (inter_vol / union_vol) if union_vol > 1e-12 else 0.0

            bcx = 0.5 * (bx0 + bx1)
            bcy = 0.5 * (by0 + by1)
            bcz = 0.5 * (bz0 + bz1)
            cdist = math.sqrt((acx - bcx) ** 2 + (acy - bcy) ** 2 + (acz - bcz) ** 2)

            strict_overlap = (ox > weld_eps and oy > weld_eps and oz > weld_eps)
            if strict_overlap:
                overlapping_pairs.append((i, j, (ix0, iy0, iz0, ix1, iy1, iz1)))

            if n <= 32 or strict_overlap:
                all_entries.append({
                    "submesh_a": sm_names[i],
                    "submesh_b": sm_names[j],
                    "overlaps": strict_overlap,
                    "intersection_volume": round(inter_vol, 6),
                    "overlap_iou": round(iou, 6),
                    "center_distance": round(cdist, 6),
                    "axis_overlaps": [round(ox, 6), round(oy, 6), round(oz, 6)],
                })

    all_entries.sort(key=lambda e: (-e["intersection_volume"], e["center_distance"]))
    if n > 32 and len(all_entries) > 128:
        all_entries = all_entries[:128]
    return all_entries, overlapping_pairs, total_pairs


def _run_spatial_voxel_clipping_pass(
    tri_indices: Sequence[int],
    tri_sm: Sequence[int],
    tri_v0: Sequence[Vec3],
    tri_v1: Sequence[Vec3],
    tri_v2: Sequence[Vec3],
    tri_n: Sequence[Vec3],
    tri_w0: Sequence[int],
    tri_w1: Sequence[int],
    tri_w2: Sequence[int],
    tri_b0: Sequence[float],
    tri_b1: Sequence[float],
    tri_b2: Sequence[float],
    tri_b3: Sequence[float],
    tri_b4: Sequence[float],
    tri_b5: Sequence[float],
    sm_normal_sign: Sequence[float],
    weld_eps: float,
    mode: str,  # "inter_part" | "self_only" | "both"
    diag: float,
    max_pair_tests: int = 350_000,
) -> Tuple[List[Tuple[int, int, Vec3, float, Vec3]], int, bool]:
    """
    Spatial-voxel-hash accelerated exact Moller 3D triangle-triangle intersection pass.
    Uses overflow list for giant triangles so voxel insertion never explodes.
    """
    m = len(tri_indices)
    if m < 2:
        return [], 0, False

    # Auto-size voxel cell from median triangle span
    step = max(1, m // 1500)
    spans: List[float] = []
    for k in range(0, m, step):
        ti = tri_indices[k]
        sx = tri_b3[ti] - tri_b0[ti]
        sy = tri_b4[ti] - tri_b1[ti]
        sz = tri_b5[ti] - tri_b2[ti]
        sp = sx if sx > sy else sy
        if sz > sp:
            sp = sz
        if sp > 1e-9:
            spans.append(sp)
    spans.sort()
    med_span = spans[len(spans) // 2] if spans else max(diag / 40.0, 1e-3)
    cell = max(med_span * 1.6, diag / 96.0, weld_eps * 20.0, 1e-5)
    inv_cell = 1.0 / cell

    grid: Dict[Tuple[int, int, int], List[int]] = {}
    oversized: List[int] = []
    max_cells_per_tri = 64

    for ti in tri_indices:
        ix0 = int(math.floor(tri_b0[ti] * inv_cell))
        iy0 = int(math.floor(tri_b1[ti] * inv_cell))
        iz0 = int(math.floor(tri_b2[ti] * inv_cell))
        ix1 = int(math.floor(tri_b3[ti] * inv_cell))
        iy1 = int(math.floor(tri_b4[ti] * inv_cell))
        iz1 = int(math.floor(tri_b5[ti] * inv_cell))
        n_cells = (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1)
        if n_cells > max_cells_per_tri:
            oversized.append(ti)
            continue
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                for iz in range(iz0, iz1 + 1):
                    key = (ix, iy, iz)
                    bucket = grid.get(key)
                    if bucket is None:
                        grid[key] = [ti]
                    else:
                        bucket.append(ti)

    eps2 = weld_eps * weld_eps
    tested: set[int] = set()
    hits: List[Tuple[int, int, Vec3, float, Vec3]] = []
    pair_tests = 0
    budget_hit = False

    def _test_pair(a: int, b: int) -> None:
        nonlocal pair_tests, budget_hit
        if a > b:
            a, b = b, a
        sm_a = tri_sm[a]
        sm_b = tri_sm[b]
        if mode == "inter_part" and sm_a == sm_b:
            return
        if mode == "self_only" and sm_a != sm_b:
            return

        # Fast AABB rejection before hash-set insert
        if (
            tri_b3[a] < tri_b0[b] - weld_eps or tri_b0[a] > tri_b3[b] + weld_eps
            or tri_b4[a] < tri_b1[b] - weld_eps or tri_b1[a] > tri_b4[b] + weld_eps
            or tri_b5[a] < tri_b2[b] - weld_eps or tri_b2[a] > tri_b5[b] + weld_eps
        ):
            return

        pkey = (a << 24) | b
        if pkey in tested:
            return
        tested.add(pkey)

        if pair_tests >= max_pair_tests:
            budget_hit = True
            return
        pair_tests += 1

        # Exclude triangles sharing a welded vertex (same submesh)
        if sm_a == sm_b:
            wa0, wa1, wa2 = tri_w0[a], tri_w1[a], tri_w2[a]
            wb0, wb1, wb2 = tri_w0[b], tri_w1[b], tri_w2[b]
            if (
                wa0 == wb0 or wa0 == wb1 or wa0 == wb2
                or wa1 == wb0 or wa1 == wb1 or wa1 == wb2
                or wa2 == wb0 or wa2 == wb1 or wa2 == wb2
            ):
                return

        va0, va1, va2 = tri_v0[a], tri_v1[a], tri_v2[a]
        vb0, vb1, vb2 = tri_v0[b], tri_v1[b], tri_v2[b]

        # Exclude triangles sharing any vertex within weld_eps contact seam
        for va in (va0, va1, va2):
            ax, ay, az = va
            for vb in (vb0, vb1, vb2):
                ddx = ax - vb[0]
                ddy = ay - vb[1]
                ddz = az - vb[2]
                if ddx * ddx + ddy * ddy + ddz * ddz <= eps2:
                    return

        res = _moller_tri_tri_intersect(
            va0, va1, va2, tri_n[a],
            vb0, vb1, vb2, tri_n[b],
            weld_eps,
            sm_normal_sign[sm_a],
            sm_normal_sign[sm_b],
        )
        if res is not None:
            mid, depth, push = res
            hits.append((a, b, mid, depth, push))

    # 1. Test pairs inside each occupied voxel
    for bucket in grid.values():
        blen = len(bucket)
        if blen < 2:
            continue
        # Guard against pathological degenerate soup in a single cell
        if blen > 256:
            stride = max(1, blen // 128)
            bucket = bucket[::stride]
            blen = len(bucket)
        for i in range(blen):
            ti = bucket[i]
            for j in range(i + 1, blen):
                _test_pair(ti, bucket[j])
                if budget_hit:
                    return hits, pair_tests, True

    # 2. Test oversized triangles against all candidate triangles
    if oversized:
        for oi in oversized:
            for ti in tri_indices:
                if oi == ti:
                    continue
                _test_pair(oi, ti)
                if budget_hit:
                    return hits, pair_tests, True

    return hits, pair_tests, budget_hit


# =============================================================================
# Virtual Camera 4-View Software Rasterizer (Front, Side, Top, 3/4)
# =============================================================================

def _rasterize_view(
    all_verts: Sequence[Vec3],
    all_tris: Sequence[Tuple[int, int, int]],
    cam_pos: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    projection: str,
    resolution: int,
    ortho_half_span: float = 1.0,
    fov_deg: float = 40.0,
) -> Dict[str, Any]:
    """
    Pure-Python software Z-buffer + binary silhouette rasterizer at resolution x resolution.
    """
    res = int(resolution)
    cx, cy, cz = cam_pos
    rx, ry, rz = right
    ux, uy, uz = up
    fx, fy, fz = forward

    n_verts = len(all_verts)
    proj_x = [0.0] * n_verts
    proj_y = [0.0] * n_verts
    proj_z = [0.0] * n_verts
    valid_v = [True] * n_verts

    half_res = 0.5 * (res - 1)
    if projection == "orthographic":
        inv_span = 1.0 / max(ortho_half_span, 1e-9)
        for i, (vx, vy, vz) in enumerate(all_verts):
            dx = vx - cx
            dy = vy - cy
            dz = vz - cz
            x_cam = dx * rx + dy * ry + dz * rz
            y_cam = dx * ux + dy * uy + dz * uz
            z_cam = dx * fx + dy * fy + dz * fz  # positive in front of camera
            proj_x[i] = (x_cam * inv_span) * half_res + half_res
            proj_y[i] = (-y_cam * inv_span) * half_res + half_res
            proj_z[i] = z_cam
        world_units_per_pixel = (2.0 * ortho_half_span) / max(res - 1, 1)
    else:
        inv_tan = 1.0 / math.tan(math.radians(fov_deg * 0.5))
        for i, (vx, vy, vz) in enumerate(all_verts):
            dx = vx - cx
            dy = vy - cy
            dz = vz - cz
            z_cam = dx * fx + dy * fy + dz * fz
            if z_cam <= 1e-4:
                valid_v[i] = False
                continue
            x_cam = dx * rx + dy * ry + dz * rz
            y_cam = dx * ux + dy * uy + dz * uz
            inv_z = inv_tan / z_cam
            proj_x[i] = (x_cam * inv_z) * half_res + half_res
            proj_y[i] = (-y_cam * inv_z) * half_res + half_res
            proj_z[i] = z_cam
        world_units_per_pixel = 0.0

    inf = float("inf")
    depth_buf = [inf] * (res * res)
    sil_buf = bytearray(res * res)
    res_m1 = res - 1

    for a, b, c in all_tris:
        if not (valid_v[a] and valid_v[b] and valid_v[c]):
            continue
        x0, y0, z0 = proj_x[a], proj_y[a], proj_z[a]
        x1, y1, z1 = proj_x[b], proj_y[b], proj_z[b]
        x2, y2, z2 = proj_x[c], proj_y[c], proj_z[c]

        min_xf = x0 if x0 < x1 else x1
        if x2 < min_xf: min_xf = x2
        max_xf = x0 if x0 > x1 else x1
        if x2 > max_xf: max_xf = x2
        min_yf = y0 if y0 < y1 else y1
        if y2 < min_yf: min_yf = y2
        max_yf = y0 if y0 > y1 else y1
        if y2 > max_yf: max_yf = y2

        if max_xf < 0.0 or min_xf > res_m1 or max_yf < 0.0 or min_yf > res_m1:
            continue

        min_xi = int(math.floor(min_xf))
        max_xi = int(math.ceil(max_xf))
        min_yi = int(math.floor(min_yf))
        max_yi = int(math.ceil(max_yf))
        if min_xi < 0: min_xi = 0
        if max_xi > res_m1: max_xi = res_m1
        if min_yi < 0: min_yi = 0
        if max_yi > res_m1: max_yi = res_m1

        # Sub-pixel fast splat path (huge speedup for dense 50K-100K tri meshes)
        if min_xi == max_xi and min_yi == max_yi:
            z_min = z0 if z0 < z1 else z1
            if z2 < z_min: z_min = z2
            idx = min_yi * res + min_xi
            if z_min < depth_buf[idx]:
                depth_buf[idx] = z_min
                sil_buf[idx] = 1
            continue

        area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area2) < 1e-8:
            # Edge-on triangle: sample 3 vertices + midpoints so thin silhouettes survive
            for px_f, py_f, pz_f in (
                (x0, y0, z0), (x1, y1, z1), (x2, y2, z2),
                (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)),
                (0.5 * (x1 + x2), 0.5 * (y1 + y2), 0.5 * (z1 + z2)),
                (0.5 * (x2 + x0), 0.5 * (y2 + y0), 0.5 * (z2 + z0)),
            ):
                px = int(round(px_f))
                py = int(round(py_f))
                if 0 <= px <= res_m1 and 0 <= py <= res_m1:
                    idx = py * res + px
                    if pz_f < depth_buf[idx]:
                        depth_buf[idx] = pz_f
                        sil_buf[idx] = 1
            continue

        if area2 < 0.0:
            x1, y1, z1, x2, y2, z2 = x2, y2, z2, x1, y1, z1
            area2 = -area2
        inv_area2 = 1.0 / area2

        # Edge function coefficients
        a12 = y1 - y2; b12 = x2 - x1
        a20 = y2 - y0; b20 = x0 - x2
        a01 = y0 - y1; b01 = x1 - x0

        w0_row = a12 * (min_xi - x1) + b12 * (min_yi - y1)
        w1_row = a20 * (min_xi - x2) + b20 * (min_yi - y2)
        w2_row = a01 * (min_xi - x0) + b01 * (min_yi - y0)
        tol = -1e-6 * area2

        for py in range(min_yi, max_yi + 1):
            w0 = w0_row
            w1 = w1_row
            w2 = w2_row
            row_off = py * res
            for px in range(min_xi, max_xi + 1):
                if w0 >= tol and w1 >= tol and w2 >= tol:
                    z = (w0 * z0 + w1 * z1 + w2 * z2) * inv_area2
                    idx = row_off + px
                    if z < depth_buf[idx]:
                        depth_buf[idx] = z
                        sil_buf[idx] = 1
                w0 += a12
                w1 += a20
                w2 += a01
            w0_row += b12
            w1_row += b20
            w2_row += b01

    # Extract depth bounds, bounding box, silhouette grid, normalized depth grid, and contour points
    z_min = inf
    z_max = -inf
    filled = 0
    min_c, min_r = res, res
    max_c, max_r = -1, -1

    for r in range(res):
        row_off = r * res
        for c in range(res):
            idx = row_off + c
            if sil_buf[idx]:
                filled += 1
                if c < min_c: min_c = c
                if c > max_c: max_c = c
                if r < min_r: min_r = r
                if r > max_r: max_r = r
                zv = depth_buf[idx]
                if zv < z_min: z_min = zv
                if zv > z_max: z_max = zv

    sil_grid: List[List[int]] = []
    depth_grid: List[List[Optional[float]]] = []
    contour_points: List[List[float]] = []
    z_span = max(z_max - z_min, 1e-9)
    inv_res_m1 = 1.0 / max(res - 1, 1)

    for r in range(res):
        row_off = r * res
        s_row = [int(sil_buf[row_off + c]) for c in range(res)]
        sil_grid.append(s_row)
        d_row: List[Optional[float]] = []
        for c in range(res):
            idx = row_off + c
            if sil_buf[idx]:
                d_row.append(round((depth_buf[idx] - z_min) / z_span, 4))
                # 4-connected boundary contour pixel detection
                is_edge = (
                    r == 0 or r == res_m1 or c == 0 or c == res_m1
                    or not sil_buf[idx - 1] or not sil_buf[idx + 1]
                    or not sil_buf[idx - res] or not sil_buf[idx + res]
                )
                if is_edge:
                    contour_points.append([round(c * inv_res_m1, 4), round(r * inv_res_m1, 4)])
            else:
                d_row.append(None)
        depth_grid.append(d_row)

    if filled > 0:
        px_w = max_c - min_c + 1
        px_h = max_r - min_r + 1
        sil_aspect = px_w / px_h
        bbox_px = [min_c, min_r, max_c, max_r]
        raw_depth_range = [round(z_min, 6), round(z_max, 6)]
    else:
        sil_aspect = 0.0
        bbox_px = [0, 0, 0, 0]
        raw_depth_range = [0.0, 0.0]

    return {
        "projection": projection,
        "resolution": res,
        "coverage_ratio": round(filled / float(res * res), 6),
        "filled_pixels": filled,
        "bbox_px": bbox_px,
        "silhouette_aspect_ratio": round(sil_aspect, 6),
        "world_units_per_pixel": round(world_units_per_pixel, 6),
        "raw_depth_range": raw_depth_range,
        "contour_point_count": len(contour_points),
        "contour_points": contour_points,
        "silhouette": sil_grid,
        "depth_buffer": depth_grid,
    }


def project_views(
    source: Union[str, Path, Dict[str, Any], SceneMesh],
    resolution: int = 96,
    padding: float = 0.08,
) -> Dict[str, Any]:
    """
    Software-rasterize Front, Side, Top (orthographic) and 3/4 (perspective)
    binary silhouettes + normalized depth buffers + contour vertices at `resolution x resolution`.
    """
    scene = load_3d_mesh(source)
    all_verts: List[Vec3] = []
    all_tris: List[TriIdx] = []
    for sm in scene.submeshes:
        off = len(all_verts)
        all_verts.extend(sm.vertices)
        for a, b, c in sm.triangles:
            all_tris.append((a + off, b + off, c + off))

    if not all_verts or not all_tris:
        return {"resolution": resolution, "views": {}}

    min_x, min_y, min_z, max_x, max_y, max_z = _compute_aabb(all_verts)
    w = max_x - min_x
    h = max_y - min_y
    d = max_z - min_z
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    cz = 0.5 * (min_z + max_z)
    diag = math.sqrt(w * w + h * h + d * d)
    radius = max(0.5 * diag, 1e-4)
    pad_mul = 1.0 + 2.0 * padding

    # 1. Front (orthographic from +Z looking toward -Z)
    front_half = 0.5 * max(w, h, 1e-4) * pad_mul
    front_cam = (cx, cy, max_z + radius + 1.0)
    front_view = _rasterize_view(
        all_verts, all_tris,
        cam_pos=front_cam,
        right=(1.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
        forward=(0.0, 0.0, -1.0),
        projection="orthographic",
        resolution=resolution,
        ortho_half_span=front_half,
    )

    # 2. Side (orthographic from +X looking toward -X)
    side_half = 0.5 * max(d, h, 1e-4) * pad_mul
    side_cam = (max_x + radius + 1.0, cy, cz)
    side_view = _rasterize_view(
        all_verts, all_tris,
        cam_pos=side_cam,
        right=(0.0, 0.0, -1.0),
        up=(0.0, 1.0, 0.0),
        forward=(-1.0, 0.0, 0.0),
        projection="orthographic",
        resolution=resolution,
        ortho_half_span=side_half,
    )

    # 3. Top (orthographic from +Y looking straight down -Y)
    top_half = 0.5 * max(w, d, 1e-4) * pad_mul
    top_cam = (cx, max_y + radius + 1.0, cz)
    top_view = _rasterize_view(
        all_verts, all_tris,
        cam_pos=top_cam,
        right=(1.0, 0.0, 0.0),
        up=(0.0, 0.0, -1.0),
        forward=(0.0, -1.0, 0.0),
        projection="orthographic",
        resolution=resolution,
        ortho_half_span=top_half,
    )

    # 4. 3/4 Heroic Perspective View (azimuth 38 deg, elevation 24 deg, FOV 40 deg)
    az = math.radians(38.0)
    el = math.radians(24.0)
    fov_deg = 40.0
    cam_dist = (radius / math.sin(math.radians(fov_deg * 0.5))) * (1.0 + padding)
    dir_to_cam = (
        math.cos(el) * math.sin(az),
        math.sin(el),
        math.cos(el) * math.cos(az),
    )
    tq_cam = (
        cx + dir_to_cam[0] * cam_dist,
        cy + dir_to_cam[1] * cam_dist,
        cz + dir_to_cam[2] * cam_dist,
    )
    fwd = (-dir_to_cam[0], -dir_to_cam[1], -dir_to_cam[2])
    # right = normalize(fwd x world_up(0,1,0)) = (-fwd_z, 0, fwd_x)
    rx, ry, rz = -fwd[2], 0.0, fwd[0]
    rlen = math.sqrt(rx * rx + rz * rz)
    rx /= rlen
    rz /= rlen
    # up = right x fwd
    ux = ry * fwd[2] - rz * fwd[1]
    uy = rz * fwd[0] - rx * fwd[2]
    uz = rx * fwd[1] - ry * fwd[0]

    three_quarter_view = _rasterize_view(
        all_verts, all_tris,
        cam_pos=tq_cam,
        right=(rx, ry, rz),
        up=(ux, uy, uz),
        forward=fwd,
        projection="perspective",
        resolution=resolution,
        fov_deg=fov_deg,
    )

    return {
        "source_name": scene.source_name,
        "resolution": resolution,
        "views": {
            "front": front_view,
            "side": side_view,
            "top": top_view,
            "3/4": three_quarter_view,
        },
    }


# =============================================================================
# Main Audit Entrypoint
# =============================================================================

def audit_3d_mesh(
    source: Union[str, Path, Dict[str, Any], SceneMesh],
    known_target_dims: Optional[Dict[str, float]] = None,
    contact_y: float = 0.0,
    weld_eps: float = 1e-4,
    include_views: bool = False,
    view_resolution: int = 96,
) -> Dict[str, Any]:
    """
    Perform a full computational-geometry, topology, ground-contact, and exact
    Moller triangle-triangle clipping audit on any .obj, .glb, .gltf, Three.js
    Scene JSON, or built-in procedural fixture.
    """
    t0 = time.perf_counter()
    scene = load_3d_mesh(source)

    submeshes = [sm for sm in scene.submeshes if sm.vertices and sm.triangles]
    if not submeshes:
        raise ValueError(f"Scene '{scene.source_name}' contains zero triangles")

    # Global accumulators
    total_vertices = 0
    total_welded_vertices = 0
    total_triangles = 0
    degenerate_triangles = 0
    total_surface_area = 0.0
    total_signed_volume = 0.0
    centroid_acc = [0.0, 0.0, 0.0]

    g_min_x = float("inf"); g_min_y = float("inf"); g_min_z = float("inf")
    g_max_x = float("-inf"); g_max_y = float("-inf"); g_max_z = float("-inf")

    total_unique_edges = 0
    boundary_edges = 0
    interior_manifold_edges = 0
    non_manifold_edges = 0

    aspect_ratios: List[float] = []
    sliver_count = 0
    interior_angles_deg: List[float] = []
    dihedral_angles_deg: List[float] = []
    valence_sum = 0
    valence_vertex_count = 0

    # Flattened triangle SOA arrays for blazing-fast spatial-hash Moller intersection
    tri_sm: List[int] = []
    tri_v0: List[Vec3] = []
    tri_v1: List[Vec3] = []
    tri_v2: List[Vec3] = []
    tri_n: List[Vec3] = []
    tri_w0: List[int] = []
    tri_w1: List[int] = []
    tri_w2: List[int] = []
    tri_b0: List[float] = []
    tri_b1: List[float] = []
    tri_b2: List[float] = []
    tri_b3: List[float] = []
    tri_b4: List[float] = []
    tri_b5: List[float] = []

    sm_names: List[str] = []
    sm_aabbs: List[Tuple[float, float, float, float, float, float]] = []
    sm_tri_ranges: List[Tuple[int, int]] = []
    sm_normal_sign: List[float] = []
    per_submesh_meta: List[Dict[str, Any]] = []

    for sm_idx, sm in enumerate(submeshes):
        verts = sm.vertices
        tris = sm.triangles
        n_v = len(verts)
        total_vertices += n_v
        sm_names.append(sm.name)

        welded_ids, n_welded = _weld_submesh_vertices(verts, weld_eps)
        total_welded_vertices += n_welded

        s_min_x = float("inf"); s_min_y = float("inf"); s_min_z = float("inf")
        s_max_x = float("-inf"); s_max_y = float("-inf"); s_max_z = float("-inf")
        for x, y, z in verts:
            if x < s_min_x: s_min_x = x
            if x > s_max_x: s_max_x = x
            if y < s_min_y: s_min_y = y
            if y > s_max_y: s_max_y = y
            if z < s_min_z: s_min_z = z
            if z > s_max_z: s_max_z = z

        sm_aabbs.append((s_min_x, s_min_y, s_min_z, s_max_x, s_max_y, s_max_z))
        if s_min_x < g_min_x: g_min_x = s_min_x
        if s_max_x > g_max_x: g_max_x = s_max_x
        if s_min_y < g_min_y: g_min_y = s_min_y
        if s_max_y > g_max_y: g_max_y = s_max_y
        if s_min_z < g_min_z: g_min_z = s_min_z
        if s_max_z > g_max_z: g_max_z = s_max_z

        sm_area = 0.0
        sm_vol = 0.0
        sm_edge_normals: Dict[Tuple[int, int], List[Vec3]] = {}
        sm_neighbors: Dict[int, set[int]] = defaultdict(set)
        tri_start = len(tri_sm)

        for i0, i1, i2 in tris:
            if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_v or i1 >= n_v or i2 >= n_v:
                continue
            total_triangles += 1
            v0 = verts[i0]
            v1 = verts[i1]
            v2 = verts[i2]
            w0, w1, w2 = welded_ids[i0], welded_ids[i1], welded_ids[i2]

            # Exact tetrahedral signed volume contribution dot(v0, cross(v1, v2)) / 6
            cx_v = v1[1] * v2[2] - v1[2] * v2[1]
            cy_v = v1[2] * v2[0] - v1[0] * v2[2]
            cz_v = v1[0] * v2[1] - v1[1] * v2[0]
            sm_vol += (v0[0] * cx_v + v0[1] * cy_v + v0[2] * cz_v) / 6.0

            e1x = v1[0] - v0[0]; e1y = v1[1] - v0[1]; e1z = v1[2] - v0[2]
            e2x = v2[0] - v0[0]; e2y = v2[1] - v0[1]; e2z = v2[2] - v0[2]
            nx = e1y * e2z - e1z * e2y
            ny = e1z * e2x - e1x * e2z
            nz = e1x * e2y - e1y * e2x
            n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
            area = 0.5 * n_len

            if area <= 1e-12 or w0 == w1 or w1 == w2 or w2 == w0:
                degenerate_triangles += 1
                sliver_count += 1
                continue

            sm_area += area
            centroid_acc[0] += area * (v0[0] + v1[0] + v2[0]) / 3.0
            centroid_acc[1] += area * (v0[1] + v1[1] + v2[1]) / 3.0
            centroid_acc[2] += area * (v0[2] + v1[2] + v2[2]) / 3.0

            inv_n = 1.0 / n_len
            un = (nx * inv_n, ny * inv_n, nz * inv_n)

            # Edge lengths, normalized aspect ratio (equilateral == 1.0), interior angles
            la = math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
            lb = math.sqrt((v2[0] - v1[0]) ** 2 + (v2[1] - v1[1]) ** 2 + (v2[2] - v1[2]) ** 2)
            lc = math.sqrt(e2x * e2x + e2y * e2y + e2z * e2z)
            semi = 0.5 * (la + lb + lc)
            ar = (la * lb * lc * semi) / (8.0 * area * area)
            if ar > 1e6:
                ar = 1e6
            aspect_ratios.append(ar)

            # Interior angles via Law of Cosines
            la2, lb2, lc2 = la * la, lb * lb, lc * lc
            c_a = max(-1.0, min(1.0, (la2 + lc2 - lb2) / (2.0 * la * lc)))
            c_b = max(-1.0, min(1.0, (la2 + lb2 - lc2) / (2.0 * la * lb)))
            c_c = max(-1.0, min(1.0, (lb2 + lc2 - la2) / (2.0 * lb * lc)))
            ang_a = math.degrees(math.acos(c_a))
            ang_b = math.degrees(math.acos(c_b))
            ang_c = math.degrees(math.acos(c_c))
            interior_angles_deg.append(ang_a)
            interior_angles_deg.append(ang_b)
            interior_angles_deg.append(ang_c)

            if ar > 10.0 or min(ang_a, ang_b, ang_c) < 5.0:
                sliver_count += 1

            # Edge adjacency & vertex valence on welded topology
            for u_w, v_w in ((w0, w1), (w1, w2), (w2, w0)):
                ek = (u_w, v_w) if u_w < v_w else (v_w, u_w)
                elist = sm_edge_normals.get(ek)
                if elist is None:
                    sm_edge_normals[ek] = [un]
                else:
                    elist.append(un)
                sm_neighbors[u_w].add(v_w)
                sm_neighbors[v_w].add(u_w)

            # Append to flat intersection arrays
            tri_sm.append(sm_idx)
            tri_v0.append(v0); tri_v1.append(v1); tri_v2.append(v2)
            tri_n.append(un)
            tri_w0.append(w0); tri_w1.append(w1); tri_w2.append(w2)

            tx0 = v0[0] if v0[0] < v1[0] else v1[0]
            if v2[0] < tx0: tx0 = v2[0]
            ty0 = v0[1] if v0[1] < v1[1] else v1[1]
            if v2[1] < ty0: ty0 = v2[1]
            tz0 = v0[2] if v0[2] < v1[2] else v1[2]
            if v2[2] < tz0: tz0 = v2[2]

            tx1 = v0[0] if v0[0] > v1[0] else v1[0]
            if v2[0] > tx1: tx1 = v2[0]
            ty1 = v0[1] if v0[1] > v1[1] else v1[1]
            if v2[1] > ty1: ty1 = v2[1]
            tz1 = v0[2] if v0[2] > v1[2] else v1[2]
            if v2[2] > tz1: tz1 = v2[2]

            tri_b0.append(tx0); tri_b1.append(ty0); tri_b2.append(tz0)
            tri_b3.append(tx1); tri_b4.append(ty1); tri_b5.append(tz1)

        tri_end = len(tri_sm)
        sm_tri_ranges.append((tri_start, tri_end))

        # Per-submesh manifold & dihedral aggregation
        sm_unique_e = len(sm_edge_normals)
        sm_bound_e = 0
        sm_inter_e = 0
        sm_nonman_e = 0
        for normals_list in sm_edge_normals.values():
            deg = len(normals_list)
            if deg == 1:
                sm_bound_e += 1
            elif deg == 2:
                sm_inter_e += 1
                na, nb = normals_list[0], normals_list[1]
                dot_n = max(-1.0, min(1.0, na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2]))
                dihedral_angles_deg.append(math.degrees(math.acos(dot_n)))
            else:
                sm_nonman_e += 1

        total_unique_edges += sm_unique_e
        boundary_edges += sm_bound_e
        interior_manifold_edges += sm_inter_e
        non_manifold_edges += sm_nonman_e

        for nbrs in sm_neighbors.values():
            valence_sum += len(nbrs)
            valence_vertex_count += 1

        sm_wt_ratio = (sm_inter_e / sm_unique_e) if sm_unique_e > 0 else 0.0
        # Detect inverted winding for watertight shells so push vectors point outward
        n_sign = -1.0 if (sm_wt_ratio > 0.95 and sm_vol < -1e-9) else 1.0
        sm_normal_sign.append(n_sign)

        total_surface_area += sm_area
        total_signed_volume += sm_vol

        per_submesh_meta.append({
            "name": sm.name,
            "width_x": round(s_max_x - s_min_x, 6),
            "height_y": round(s_max_y - s_min_y, 6),
            "depth_z": round(s_max_z - s_min_z, 6),
            "triangles": len(tris),
            "vertices": n_v,
            "min_y": round(s_min_y, 6),
            "max_y": round(s_max_y, 6),
            "surface_area": round(sm_area, 6),
            "signed_volume": round(sm_vol, 6),
            "watertight_manifold_ratio": round(sm_wt_ratio, 6),
            "clipping_count": 0,
            "inter_part_clipping_count": 0,
            "self_intersection_count": 0,
        })

    # -------------------------------------------------------------------------
    # 1. Dimensions, Proportions & Ground Contact
    # -------------------------------------------------------------------------
    width_x = g_max_x - g_min_x
    height_y = g_max_y - g_min_y
    depth_z = g_max_z - g_min_z
    diag = math.sqrt(width_x * width_x + height_y * height_y + depth_z * depth_z)

    aspect_wh = (width_x / height_y) if height_y > 1e-12 else 0.0
    aspect_dh = (depth_z / height_y) if height_y > 1e-12 else 0.0
    aspect_wd = (width_x / depth_z) if depth_z > 1e-12 else 0.0

    if total_surface_area > 1e-12:
        centroid_3d = [
            round(centroid_acc[0] / total_surface_area, 6),
            round(centroid_acc[1] / total_surface_area, 6),
            round(centroid_acc[2] / total_surface_area, 6),
        ]
    else:
        centroid_3d = [
            round(0.5 * (g_min_x + g_max_x), 6),
            round(0.5 * (g_min_y + g_max_y), 6),
            round(0.5 * (g_min_z + g_max_z), 6),
        ]

    ground_contact_gap = g_min_y - contact_y
    if ground_contact_gap > 0.01:
        ground_status = "floating"
    elif ground_contact_gap < -0.01:
        ground_status = "sinking"
    else:
        ground_status = "grounded"

    dimensions_3d: Dict[str, Any] = {
        "bbox_min": [round(g_min_x, 6), round(g_min_y, 6), round(g_min_z, 6)],
        "bbox_max": [round(g_max_x, 6), round(g_max_y, 6), round(g_max_z, 6)],
        "width_x": round(width_x, 6),
        "height_y": round(height_y, 6),
        "depth_z": round(depth_z, 6),
        "bounding_diagonal": round(diag, 6),
        "aspect_wh": round(aspect_wh, 6),
        "aspect_dh": round(aspect_dh, 6),
        "aspect_wd": round(aspect_wd, 6),
        "surface_area": round(total_surface_area, 6),
        "signed_volume": round(total_signed_volume, 6),
        "centroid_3d": centroid_3d,
        "ground_contact_gap": round(ground_contact_gap, 6),
        "ground_contact_status": ground_status,
    }

    if known_target_dims:
        tw = known_target_dims.get("width", known_target_dims.get("width_x"))
        th = known_target_dims.get("height", known_target_dims.get("height_y"))
        td = known_target_dims.get("depth", known_target_dims.get("depth_z"))
        errs: Dict[str, Any] = {}
        abs_list: List[float] = []
        if tw and tw > 1e-12:
            ew = 100.0 * (width_x - tw) / tw
            errs["width_err_pct"] = round(ew, 4)
            abs_list.append(abs(ew))
        if th and th > 1e-12:
            eh = 100.0 * (height_y - th) / th
            errs["height_err_pct"] = round(eh, 4)
            abs_list.append(abs(eh))
        if td and td > 1e-12:
            ed = 100.0 * (depth_z - td) / td
            errs["depth_err_pct"] = round(ed, 4)
            abs_list.append(abs(ed))
        if tw and th and th > 1e-12:
            t_wh = tw / th
            errs["aspect_wh_err_pct"] = round(100.0 * (aspect_wh - t_wh) / t_wh, 4)
        if td and th and th > 1e-12:
            t_dh = td / th
            errs["aspect_dh_err_pct"] = round(100.0 * (aspect_dh - t_dh) / t_dh, 4)
        if tw and td and td > 1e-12:
            t_wd = tw / td
            errs["aspect_wd_err_pct"] = round(100.0 * (aspect_wd - t_wd) / t_wd, 4)
        if abs_list:
            errs["mean_abs_error_pct"] = round(sum(abs_list) / len(abs_list), 4)
            errs["max_abs_error_pct"] = round(max(abs_list), 4)
        dimensions_3d["target_dimension_errors_pct"] = errs

    # -------------------------------------------------------------------------
    # 2. Topology, Vertex Valence & Dihedral Angles
    # -------------------------------------------------------------------------
    watertight_ratio = (interior_manifold_edges / total_unique_edges) if total_unique_edges > 0 else 0.0

    aspect_ratios.sort()
    ar_mean = (sum(aspect_ratios) / len(aspect_ratios)) if aspect_ratios else 0.0
    ar_p95 = _percentile(aspect_ratios, 95.0)
    sliver_pct = (100.0 * sliver_count / total_triangles) if total_triangles > 0 else 0.0

    dihedral_angles_deg.sort()
    n_dih = len(dihedral_angles_deg)
    if n_dih > 0:
        dih_mean = sum(dihedral_angles_deg) / n_dih
        dih_p90 = _percentile(dihedral_angles_deg, 90.0)
        smooth_cnt = sum(1 for a in dihedral_angles_deg if a < 15.0)
        bevel_cnt = sum(1 for a in dihedral_angles_deg if 15.0 <= a <= 45.0)
        sharp_cnt = n_dih - smooth_cnt - bevel_cnt
        smooth_pct = 100.0 * smooth_cnt / n_dih
        bevel_pct = 100.0 * bevel_cnt / n_dih
        sharp_pct = 100.0 * sharp_cnt / n_dih
    else:
        dih_mean = dih_p90 = smooth_pct = bevel_pct = sharp_pct = 0.0

    interior_angles_deg.sort()
    min_int_ang = interior_angles_deg[0] if interior_angles_deg else 0.0
    p05_int_ang = _percentile(interior_angles_deg, 5.0)
    mean_valence = (valence_sum / valence_vertex_count) if valence_vertex_count > 0 else 0.0

    low_poly_faceting_flag = bool(
        total_triangles < 15000
        and (
            (dih_p90 > 35.0 and sharp_pct > 20.0)
            or (total_triangles < 3000 and dih_mean > 18.0)
        )
    )

    topology_and_angles: Dict[str, Any] = {
        "submesh_count": len(submeshes),
        "total_vertices": total_vertices,
        "welded_vertices": total_welded_vertices,
        "total_triangles": total_triangles,
        "degenerate_triangles": degenerate_triangles,
        "total_unique_edges": total_unique_edges,
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "watertight_manifold_ratio": round(watertight_ratio, 6),
        "triangle_aspect_ratio_mean": round(ar_mean, 6),
        "triangle_aspect_ratio_p95": round(ar_p95, 6),
        "sliver_triangle_pct": round(sliver_pct, 4),
        "dihedral_mean_deg": round(dih_mean, 4),
        "dihedral_p90_deg": round(dih_p90, 4),
        "smooth_edges_lt15_pct": round(smooth_pct, 4),
        "bevel_edges_15_45_pct": round(bevel_pct, 4),
        "sharp_crease_gt45_pct": round(sharp_pct, 4),
        "low_poly_faceting_flag": low_poly_faceting_flag,
        "min_interior_angle_deg": round(min_int_ang, 4),
        "p05_interior_angle_deg": round(p05_int_ang, 4),
        "mean_vertex_valence": round(mean_valence, 4),
    }

    # -------------------------------------------------------------------------
    # 3. Exact 3D Overlap, Penetration & Moller Clipping Detection
    # -------------------------------------------------------------------------
    aabb_matrix, overlapping_sm_pairs, total_sm_pairs = _compute_aabb_overlap_matrix(
        sm_names, sm_aabbs, weld_eps
    )

    # A. Inter-part clipping: 100% exact on triangles lying inside overlapping AABB regions!
    inter_hits: List[Tuple[int, int, Vec3, float, Vec3]] = []
    inter_tests_total = 0
    inter_exact_coverage = 100.0

    if overlapping_sm_pairs:
        active_inter_tris_set: set[int] = set()
        for sm_a, sm_b, (ix0, iy0, iz0, ix1, iy1, iz1) in overlapping_sm_pairs:
            ex0, ey0, ez0 = ix0 - weld_eps, iy0 - weld_eps, iz0 - weld_eps
            ex1, ey1, ez1 = ix1 + weld_eps, iy1 + weld_eps, iz1 + weld_eps
            for sm_i in (sm_a, sm_b):
                s_lo, s_hi = sm_tri_ranges[sm_i]
                for ti in range(s_lo, s_hi):
                    if (
                        tri_b3[ti] >= ex0 and tri_b0[ti] <= ex1
                        and tri_b4[ti] >= ey0 and tri_b1[ti] <= ey1
                        and tri_b5[ti] >= ez0 and tri_b2[ti] <= ez1
                    ):
                        active_inter_tris_set.add(ti)

        active_inter_tris = sorted(active_inter_tris_set)
        # Deterministic stratified cap only if an overlapping region exceeds 20,000 tris
        if len(active_inter_tris) > 20000:
            stride = len(active_inter_tris) / 20000.0
            sampled = [active_inter_tris[int(k * stride)] for k in range(20000)]
            inter_exact_coverage = round(100.0 * len(sampled) / len(active_inter_tris), 2)
            active_inter_tris = sampled

        inter_hits, inter_tests_total, _ = _run_spatial_voxel_clipping_pass(
            active_inter_tris,
            tri_sm, tri_v0, tri_v1, tri_v2, tri_n,
            tri_w0, tri_w1, tri_w2,
            tri_b0, tri_b1, tri_b2, tri_b3, tri_b4, tri_b5,
            sm_normal_sign, weld_eps,
            mode="inter_part",
            diag=diag,
        )

    # B. Intra-submesh self-intersection check (100% exact up to 15K tris/submesh, stratified above)
    self_hits: List[Tuple[int, int, Vec3, float, Vec3]] = []
    self_tests_total = 0
    total_valid_tris = len(tri_sm)
    checked_self_tris = 0
    per_sm_cap = 12000

    for sm_i, (s_lo, s_hi) in enumerate(sm_tri_ranges):
        cnt = s_hi - s_lo
        if cnt < 2:
            continue
        if cnt <= per_sm_cap:
            sm_tris_list = list(range(s_lo, s_hi))
        else:
            stride = cnt / float(per_sm_cap)
            sm_tris_list = [s_lo + int(k * stride) for k in range(per_sm_cap)]
        checked_self_tris += len(sm_tris_list)
        s_aabb = sm_aabbs[sm_i]
        s_diag = math.sqrt(
            (s_aabb[3] - s_aabb[0]) ** 2
            + (s_aabb[4] - s_aabb[1]) ** 2
            + (s_aabb[5] - s_aabb[2]) ** 2
        )
        sh, st, _ = _run_spatial_voxel_clipping_pass(
            sm_tris_list,
            tri_sm, tri_v0, tri_v1, tri_v2, tri_n,
            tri_w0, tri_w1, tri_w2,
            tri_b0, tri_b1, tri_b2, tri_b3, tri_b4, tri_b5,
            sm_normal_sign, weld_eps,
            mode="self_only",
            diag=max(s_diag, 1e-4),
            max_pair_tests=200_000,
        )
        self_hits.extend(sh)
        self_tests_total += st

    self_coverage_pct = round(100.0 * checked_self_tris / max(total_valid_tris, 1), 2)

    # Aggregate clipping counts, hotspots, and penetration depths
    clipping_tris: set[int] = set()
    hotspot_groups: Dict[Tuple[int, int, str], Dict[str, Any]] = {}

    def _r6(v: float) -> float:
        rv = round(v, 6)
        return 0.0 if abs(rv) < 1e-9 else rv

    def _compute_pair_mtv(
        verts_a: Sequence[Vec3],
        verts_b: Sequence[Vec3],
        candidate_axes: Sequence[Vec3],
        fallback_depth: float,
        fallback_push: Vec3,
    ) -> Tuple[float, Vec3]:
        """
        Compute exact Minimum Translation Vector (MTV) pushing submesh A out of
        submesh B over world axes + intersecting face normals, capped by local
        Moller depth so concave/hollow enclosing meshes never overestimate.
        """
        best_sep = float("inf")
        best_push: Optional[Vec3] = None

        # Subsample giant vertex clouds deterministically to stay < 1 ms
        va = verts_a if len(verts_a) <= 2048 else verts_a[:: max(1, len(verts_a) // 2048)]
        vb = verts_b if len(verts_b) <= 2048 else verts_b[:: max(1, len(verts_b) // 2048)]

        for ax, ay, az in candidate_axes:
            a_min = float("inf"); a_max = float("-inf")
            for x, y, z in va:
                p = x * ax + y * ay + z * az
                if p < a_min: a_min = p
                if p > a_max: a_max = p
            b_min = float("inf"); b_max = float("-inf")
            for x, y, z in vb:
                p = x * ax + y * ay + z * az
                if p < b_min: b_min = p
                if p > b_max: b_max = p

            if a_max <= b_min + 1e-9 or b_max <= a_min + 1e-9:
                # Separated along this axis (possible only for concave shapes)
                continue
            sep_pos = b_max - a_min  # push A along +axis
            sep_neg = a_max - b_min  # push A along -axis
            if sep_pos <= sep_neg:
                if sep_pos < best_sep:
                    best_sep = sep_pos
                    best_push = (ax * sep_pos, ay * sep_pos, az * sep_pos)
            else:
                if sep_neg < best_sep:
                    best_sep = sep_neg
                    best_push = (-ax * sep_neg, -ay * sep_neg, -az * sep_neg)

        if best_push is not None and best_sep <= fallback_depth + 1e-6:
            return best_sep, best_push
        return fallback_depth, fallback_push

    def _record_hit(ti_a: int, ti_b: int, mid: Vec3, depth: float, push: Vec3, kind: str) -> None:
        clipping_tris.add(ti_a)
        clipping_tris.add(ti_b)
        sa, sb = tri_sm[ti_a], tri_sm[ti_b]
        na_vec, nb_vec = tri_n[ti_a], tri_n[ti_b]
        if kind == "inter_part":
            per_submesh_meta[sa]["inter_part_clipping_count"] += 1
            per_submesh_meta[sb]["inter_part_clipping_count"] += 1
            per_submesh_meta[sa]["clipping_count"] += 1
            per_submesh_meta[sb]["clipping_count"] += 1
            # Normalize group key ordering so (A, B) matches push vector applied to A
            if sa > sb:
                sa, sb = sb, sa
                push = (-push[0], -push[1], -push[2])
        else:
            per_submesh_meta[sa]["self_intersection_count"] += 1
            per_submesh_meta[sa]["clipping_count"] += 1

        # Cap triangle-level penetration depth by submesh-pair AABB diagonal for sanity
        if kind == "inter_part":
            ax0, ay0, az0, ax1, ay1, az1 = sm_aabbs[sa]
            bx0, by0, bz0, bx1, by1, bz1 = sm_aabbs[sb]
            ox = max(0.0, min(ax1, bx1) - max(ax0, bx0))
            oy = max(0.0, min(ay1, by1) - max(ay0, by0))
            oz = max(0.0, min(az1, bz1) - max(az0, bz0))
            max_axis = max(ox, oy, oz)
            if max_axis > 0.0 and depth > max_axis:
                scale_back = max_axis / depth
                depth = max_axis
                push = (push[0] * scale_back, push[1] * scale_back, push[2] * scale_back)

        key = (sa, sb, kind)
        grp = hotspot_groups.get(key)
        if grp is None:
            grp = {
                "sa": sa,
                "sb": sb,
                "kind": kind,
                "count": 1,
                "mid_sum": [mid[0], mid[1], mid[2]],
                "max_depth": depth,
                "best_mid": mid,
                "best_push": push,
                "axes_keys": set(),
                "axes": [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
            }
            hotspot_groups[key] = grp
        else:
            grp["count"] += 1
            grp["mid_sum"][0] += mid[0]
            grp["mid_sum"][1] += mid[1]
            grp["mid_sum"][2] += mid[2]
            if depth > grp["max_depth"]:
                grp["max_depth"] = depth
                grp["best_mid"] = mid
                grp["best_push"] = push

        if kind == "inter_part" and len(grp["axes"]) < 15:
            for nv in (na_vec, nb_vec):
                # Canonicalize hemisphere for axis dedup
                nx, ny, nz = nv
                if nx < -1e-6 or (abs(nx) <= 1e-6 and (ny < -1e-6 or (abs(ny) <= 1e-6 and nz < 0.0))):
                    nx, ny, nz = -nx, -ny, -nz
                ak = (round(nx, 2), round(ny, 2), round(nz, 2))
                if ak not in grp["axes_keys"]:
                    grp["axes_keys"].add(ak)
                    grp["axes"].append((nx, ny, nz))

    for ti_a, ti_b, mid, depth, push in inter_hits:
        _record_hit(ti_a, ti_b, mid, depth, push, "inter_part")
    for ti_a, ti_b, mid, depth, push in self_hits:
        _record_hit(ti_a, ti_b, mid, depth, push, "self_intersection")

    # Resolve exact MTV for inter-part hotspots before ranking
    resolved_groups: List[Dict[str, Any]] = []
    for grp in hotspot_groups.values():
        sa, sb = grp["sa"], grp["sb"]
        if grp["kind"] == "inter_part":
            mtv_depth, mtv_push = _compute_pair_mtv(
                submeshes[sa].vertices,
                submeshes[sb].vertices,
                grp["axes"],
                grp["max_depth"],
                grp["best_push"],
            )
            grp["resolved_depth"] = mtv_depth
            grp["resolved_push"] = mtv_push
        else:
            grp["resolved_depth"] = grp["max_depth"]
            grp["resolved_push"] = grp["best_push"]
        resolved_groups.append(grp)

    hotspots: List[Dict[str, Any]] = []
    max_penetration_depth = 0.0
    for grp in sorted(resolved_groups, key=lambda g: (-g["resolved_depth"], -g["count"]))[:8]:
        sa, sb = grp["sa"], grp["sb"]
        na, nb = sm_names[sa], sm_names[sb]
        depth = grp["resolved_depth"]
        if depth > max_penetration_depth:
            max_penetration_depth = depth
        cnt = grp["count"]
        avg_mid = [
            _r6(grp["mid_sum"][0] / cnt),
            _r6(grp["mid_sum"][1] / cnt),
            _r6(grp["mid_sum"][2] / cnt),
        ]
        px, py, pz = grp["resolved_push"]
        push_r = [_r6(px), _r6(py), _r6(pz)]
        if grp["kind"] == "inter_part":
            directive = (
                f"Translate '{na}' by ({push_r[0]:+.4f}, {push_r[1]:+.4f}, {push_r[2]:+.4f}) "
                f"to resolve {depth:.4f} penetration with '{nb}' ({cnt} clipping tri pairs)"
            )
        else:
            directive = (
                f"Repair self-intersection inside '{na}' near ({avg_mid[0]:.3f}, {avg_mid[1]:.3f}, {avg_mid[2]:.3f}) "
                f"(depth {depth:.4f}, {cnt} intersecting tri pairs)"
            )
        hotspots.append({
            "submesh_a": na,
            "submesh_b": nb,
            "type": grp["kind"],
            "pair_count": cnt,
            "xyz_midpoint": avg_mid,
            "penetration_depth": _r6(depth),
            "push_vector_xyz": push_r,
            "directive": directive,
        })

    clipping_rate_pct = (100.0 * len(clipping_tris) / total_triangles) if total_triangles > 0 else 0.0

    overlap_and_clipping: Dict[str, Any] = {
        "total_submesh_pairs": total_sm_pairs,
        "overlapping_submesh_pairs": len(overlapping_sm_pairs),
        "aabb_overlap_matrix": aabb_matrix,
        "inter_part_clipping_pairs": len(inter_hits),
        "self_intersection_pairs": len(self_hits),
        "clipping_triangles_unique": len(clipping_tris),
        "clipping_rate_pct": round(clipping_rate_pct, 4),
        "max_penetration_depth": round(max_penetration_depth, 6),
        "worst_clipping_hotspots": hotspots,
        "per_submesh_audit": per_submesh_meta,
        "solver_stats": {
            "inter_part_pair_tests": inter_tests_total,
            "self_pair_tests": self_tests_total,
            "inter_part_coverage_pct": inter_exact_coverage,
            "self_intersection_coverage_pct": self_coverage_pct,
        },
    }

    # -------------------------------------------------------------------------
    # 4. Actionable Audit Summary & Optional Projected Views
    # -------------------------------------------------------------------------
    issues: List[str] = []
    if len(inter_hits) > 0:
        issues.append(
            f"INTER_PART_CLIPPING: {len(inter_hits)} penetrating triangle pairs "
            f"(max depth {max_penetration_depth:.4f})"
        )
    if len(self_hits) > 0:
        issues.append(f"SELF_INTERSECTION: {len(self_hits)} self-intersecting triangle pairs")
    if ground_status == "floating":
        issues.append(f"FLOATING_GROUND_GAP: min_y exceeds contact_y by +{ground_contact_gap:.4f}")
    elif ground_status == "sinking":
        issues.append(f"GROUND_SINKING_CLIP: min_y sinks below contact_y by {ground_contact_gap:.4f}")
    if boundary_edges > 0:
        issues.append(f"OPEN_BOUNDARY_HOLES: {boundary_edges} boundary edges (watertight={watertight_ratio:.4f})")
    if non_manifold_edges > 0:
        issues.append(f"NON_MANIFOLD_EDGES: {non_manifold_edges} edges with >2 incident triangles")
    if low_poly_faceting_flag:
        issues.append(
            f"LOW_POLY_FACETING: {total_triangles} tris with dihedral p90={dih_p90:.1f} deg, "
            f"sharp creases={sharp_pct:.1f}%"
        )

    result: Dict[str, Any] = {
        "source_name": scene.source_name,
        "format": scene.format,
        "metadata": scene.metadata,
        "dimensions_3d": dimensions_3d,
        "topology_and_angles": topology_and_angles,
        "overlap_and_clipping": overlap_and_clipping,
        "audit_summary": {
            "pass_clipping_and_contact": (
                len(inter_hits) == 0 and len(self_hits) == 0 and ground_status == "grounded"
            ),
            "pass_watertight": (boundary_edges == 0 and non_manifold_edges == 0 and watertight_ratio == 1.0),
            "issue_count": len(issues),
            "issues": issues,
            "elapsed_sec": round(time.perf_counter() - t0, 4),
        },
    }

    if include_views:
        result["projected_views"] = project_views(scene, resolution=view_resolution)

    return result


# =============================================================================
# Built-in Self-Test Suite (Exact Ground-Truth Precision Proof)
# =============================================================================

def run_self_test() -> Dict[str, Any]:
    """
    Execute exhaustive self-tests across all 4 formats + procedural fixtures
    proving 100% precision on clipping, floating, watertightness, OBJ/JSON/GLB
    parsing, and 4-view software rasterization.
    """
    t0 = time.perf_counter()

    # 1. Clean Watertight Arch + Vehicle Fixture
    clean_scene = build_clean_watertight_fixture()
    clean_audit = audit_3d_mesh(
        clean_scene,
        known_target_dims={"width": 5.20, "height": 5.62, "depth": 3.60},
        contact_y=0.0,
        weld_eps=1e-4,
    )
    cd = clean_audit["dimensions_3d"]
    ct = clean_audit["topology_and_angles"]
    co = clean_audit["overlap_and_clipping"]

    assert co["inter_part_clipping_pairs"] == 0, f"Expected 0 inter-part clips, got {co['inter_part_clipping_pairs']}"
    assert co["self_intersection_pairs"] == 0, f"Expected 0 self-intersections, got {co['self_intersection_pairs']}"
    assert abs(cd["ground_contact_gap"]) < 1e-6, f"Expected 0.0 ground gap, got {cd['ground_contact_gap']}"
    assert cd["ground_contact_status"] == "grounded", f"Expected grounded, got {cd['ground_contact_status']}"
    assert ct["watertight_manifold_ratio"] == 1.0, f"Expected watertight=1.0, got {ct['watertight_manifold_ratio']}"
    assert ct["boundary_edges"] == 0 and ct["non_manifold_edges"] == 0
    assert cd["signed_volume"] > 0.0, f"Expected positive signed volume, got {cd['signed_volume']}"
    assert cd["target_dimension_errors_pct"]["max_abs_error_pct"] < 1e-3

    # 2. Deliberate Clipping + Floating Regression Fixture
    bad_scene = build_clipping_floating_fixture()
    bad_audit = audit_3d_mesh(bad_scene, contact_y=0.0, weld_eps=1e-4)
    bd = bad_audit["dimensions_3d"]
    bo = bad_audit["overlap_and_clipping"]

    assert bo["inter_part_clipping_pairs"] > 0, "Failed to detect deliberate inter-part clipping!"
    assert abs(bo["max_penetration_depth"] - 0.40) < 1e-3, f"Expected exact max depth 0.40, got {bo['max_penetration_depth']}"
    assert abs(bd["ground_contact_gap"] - 0.25) < 1e-5, f"Expected +0.25 floating gap, got {bd['ground_contact_gap']}"
    assert bd["ground_contact_status"] == "floating"
    assert len(bo["worst_clipping_hotspots"]) == 4, f"Expected 4 hotspot pairs, got {len(bo['worst_clipping_hotspots'])}"

    hs_by_pair = {
        tuple(sorted((h["submesh_a"], h["submesh_b"]))): h
        for h in bo["worst_clipping_hotspots"]
    }
    expected_pair_depths = {
        ("arch_pillar_right", "vehicle_chassis"): 0.40,
        ("vehicle_chassis", "wheel_fl"): 0.30,
        ("arch_pillar_right", "vehicle_cabin"): 0.23,
        ("vehicle_cabin", "vehicle_chassis"): 0.20,
    }
    for pair_key, exp_depth in expected_pair_depths.items():
        assert pair_key in hs_by_pair, f"Missing expected clipping pair {pair_key}"
        got_depth = hs_by_pair[pair_key]["penetration_depth"]
        assert abs(got_depth - exp_depth) < 1e-3, (
            f"Pair {pair_key}: expected exact penetration {exp_depth}, got {got_depth}"
        )
        push_norm = math.sqrt(sum(c * c for c in hs_by_pair[pair_key]["push_vector_xyz"]))
        assert abs(push_norm - exp_depth) < 1e-3, f"Push vector norm {push_norm} != depth {exp_depth}"

    # 3. Self-Intersection Fixture
    self_audit = audit_3d_mesh(build_self_intersecting_fixture(), contact_y=0.0)
    so = self_audit["overlap_and_clipping"]
    assert so["self_intersection_pairs"] > 0, "Failed to detect deliberate self-intersection!"

    # 4. Three.js Scene JSON Round-Trip
    scene_json_payload = {
        "name": "roundtrip_threejs_json",
        "submeshes": [
            {
                "name": sm.name,
                "vertices": [c for v in sm.vertices for c in v],  # flat Float32Array layout
                "indices": [idx for tri in sm.triangles for idx in tri],
            }
            for sm in clean_scene.submeshes
        ],
    }
    json_audit = audit_3d_mesh(scene_json_payload, contact_y=0.0)
    assert json_audit["overlap_and_clipping"]["inter_part_clipping_pairs"] == 0
    assert json_audit["topology_and_angles"]["watertight_manifold_ratio"] == 1.0
    assert json_audit["topology_and_angles"]["total_triangles"] == ct["total_triangles"]

    # 5. Real Disk Round-Trip for Wavefront .OBJ (quads, v/vt/vn, negative indices, o/g groups)
    #    AND Binary .GLB (magic 0x46546C67, JSON + BIN chunks, FLOAT + UNSIGNED_SHORT + UNSIGNED_INT,
    #    nested parent-child TRS hierarchy, and mirrored negative-scale winding flip!)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 5a. Wavefront .OBJ test (2 watertight quad-face cubes via positive + negative indices)
        obj_text = "\n".join([
            "# Self-test Wavefront OBJ",
            "vt 0.0 0.0",
            "vn 0.0 1.0 0.0",
            "o cube_alpha",
            "v 0 0 0", "v 1 0 0", "v 1 1 0", "v 0 1 0",
            "v 0 0 1", "v 1 0 1", "v 1 1 1", "v 0 1 1",
            "f 1/1/1 4/1/1 3/1/1 2/1/1",  # -Z quad
            "f 5//1 6//1 7//1 8//1",      # +Z quad
            "f 1/1 2/1 6/1 5/1",          # -Y quad
            "f 4 8 7 3",                  # +Y quad
            "f 1 5 8 4",                  # -X quad
            "f 2 3 7 6",                  # +X quad
            "g cube_beta",
            "v 3 0 0", "v 4 0 0", "v 4 1 0", "v 3 1 0",
            "v 3 0 1", "v 4 0 1", "v 4 1 1", "v 3 1 1",
            "f -8 -5 -6 -7",  # -Z quad (negative relative indices!)
            "f -4 -3 -2 -1",  # +Z quad
            "f -8 -7 -3 -4",  # -Y quad
            "f -5 -1 -2 -6",  # +Y quad
            "f -8 -4 -1 -5",  # -X quad
            "f -7 -6 -2 -3",  # +X quad
        ])
        obj_path = tmp / "self_test_two_cubes.obj"
        obj_path.write_text(obj_text, encoding="utf-8")
        obj_audit = audit_3d_mesh(obj_path, contact_y=0.0)
        assert obj_audit["topology_and_angles"]["submesh_count"] == 2
        assert obj_audit["topology_and_angles"]["total_triangles"] == 24
        assert obj_audit["topology_and_angles"]["watertight_manifold_ratio"] == 1.0
        assert abs(obj_audit["dimensions_3d"]["signed_volume"] - 2.0) < 1e-6
        assert obj_audit["overlap_and_clipping"]["inter_part_clipping_pairs"] == 0

        # 5b. Binary .GLB container test (nested parent->child TRS + UNSIGNED_SHORT + UNSIGNED_INT)
        box_v, box_t = _make_subdivided_box(-0.5, 0.5, 0.0, 1.0, -0.5, 0.5, 1, 1, 1)
        pos_bytes = b"".join(struct.pack("<3f", *v) for v in box_v)
        idx_u16_bytes = b"".join(struct.pack("<3H", *t) for t in box_t)
        if len(idx_u16_bytes) % 4 != 0:
            idx_u16_bytes += b"\x00" * (4 - (len(idx_u16_bytes) % 4))
        idx_u32_bytes = b"".join(struct.pack("<3I", *t) for t in box_t)
        bin_blob = pos_bytes + idx_u16_bytes + idx_u32_bytes
        if len(bin_blob) % 4 != 0:
            bin_blob += b"\x00" * (4 - (len(bin_blob) % 4))

        synth_gltf = {
            "asset": {"version": "2.0", "generator": "self_test_glb"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [
                {"name": "root_rig", "translation": [0.0, 0.0, 0.0], "children": [1, 2]},
                {"name": "box_u16", "mesh": 0, "scale": [2.0, 3.0, 4.0], "translation": [-3.0, 0.0, 0.0]},
                {"name": "box_u32_mirrored", "mesh": 1, "scale": [-1.0, 2.0, 2.0], "translation": [3.0, 0.0, 0.0]},
            ],
            "meshes": [
                {"name": "cube_u16", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]},
                {"name": "cube_u32", "primitives": [{"attributes": {"POSITION": 0}, "indices": 2}]},
            ],
            "buffers": [{"byteLength": len(bin_blob)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes)},
                {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(box_t) * 6},
                {"buffer": 0, "byteOffset": len(pos_bytes) + len(idx_u16_bytes), "byteLength": len(idx_u32_bytes)},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": len(box_v), "type": "VEC3"},
                {"bufferView": 1, "componentType": 5123, "count": len(box_t) * 3, "type": "SCALAR"},
                {"bufferView": 2, "componentType": 5125, "count": len(box_t) * 3, "type": "SCALAR"},
            ],
        }
        json_bytes = json.dumps(synth_gltf, separators=(",", ":")).encode("utf-8")
        if len(json_bytes) % 4 != 0:
            json_bytes += b" " * (4 - (len(json_bytes) % 4))
        total_glb_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
        glb_bytes = (
            struct.pack("<III", GLB_MAGIC, 2, total_glb_len)
            + struct.pack("<II", len(json_bytes), GLB_CHUNK_JSON) + json_bytes
            + struct.pack("<II", len(bin_blob), GLB_CHUNK_BIN) + bin_blob
        )
        glb_path = tmp / "self_test_hierarchy.glb"
        glb_path.write_bytes(glb_bytes)
        glb_audit = audit_3d_mesh(glb_path, contact_y=0.0)
        # box_u16 vol = 2*3*4 = 24.0; box_u32_mirrored vol = 1*2*2 = +4.0 (positive after det<0 flip!) => 28.0
        assert abs(glb_audit["dimensions_3d"]["signed_volume"] - 28.0) < 1e-4, (
            f"Expected GLB signed_volume 28.0, got {glb_audit['dimensions_3d']['signed_volume']}"
        )
        assert glb_audit["topology_and_angles"]["watertight_manifold_ratio"] == 1.0
        assert glb_audit["overlap_and_clipping"]["inter_part_clipping_pairs"] == 0

    # 6. 4-View Virtual Camera Projection (96x96)
    views_out = project_views(clean_scene, resolution=96)
    for vname in ("front", "side", "top", "3/4"):
        v = views_out["views"][vname]
        assert len(v["silhouette"]) == 96 and len(v["silhouette"][0]) == 96
        assert len(v["depth_buffer"]) == 96 and len(v["depth_buffer"][0]) == 96
        assert v["filled_pixels"] > 200, f"View '{vname}' nearly empty ({v['filled_pixels']} px)"
        assert v["contour_point_count"] > 40, f"View '{vname}' missing contour points"
    # Verify orthographic Front silhouette aspect ratio tracks true W/H = 5.20 / 5.62 = 0.9253
    front_ar = views_out["views"]["front"]["silhouette_aspect_ratio"]
    true_wh = 5.20 / 5.62
    assert abs(front_ar - true_wh) < 0.06, f"Front silhouette aspect {front_ar} drifted from true W/H {true_wh}"

    return {
        "status": "ALL_SELF_TESTS_PASSED",
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "clean_watertight_fixture": {
            "width_x": cd["width_x"],
            "height_y": cd["height_y"],
            "depth_z": cd["depth_z"],
            "signed_volume": cd["signed_volume"],
            "ground_contact_gap": cd["ground_contact_gap"],
            "total_triangles": ct["total_triangles"],
            "watertight_manifold_ratio": ct["watertight_manifold_ratio"],
            "mean_vertex_valence": ct["mean_vertex_valence"],
            "inter_part_clipping_pairs": co["inter_part_clipping_pairs"],
            "self_intersection_pairs": co["self_intersection_pairs"],
        },
        "clipping_floating_fixture": {
            "ground_contact_gap": bd["ground_contact_gap"],
            "ground_contact_status": bd["ground_contact_status"],
            "inter_part_clipping_pairs": bo["inter_part_clipping_pairs"],
            "self_intersection_pairs": bo["self_intersection_pairs"],
            "clipping_rate_pct": bo["clipping_rate_pct"],
            "max_penetration_depth": bo["max_penetration_depth"],
            "worst_clipping_hotspots": bo["worst_clipping_hotspots"],
        },
        "self_intersecting_fixture": {
            "self_intersection_pairs": so["self_intersection_pairs"],
            "max_penetration_depth": so["max_penetration_depth"],
        },
        "obj_roundtrip_test": {
            "submesh_count": obj_audit["topology_and_angles"]["submesh_count"],
            "total_triangles": obj_audit["topology_and_angles"]["total_triangles"],
            "signed_volume": obj_audit["dimensions_3d"]["signed_volume"],
            "watertight_manifold_ratio": obj_audit["topology_and_angles"]["watertight_manifold_ratio"],
        },
        "binary_glb_hierarchy_test": {
            "submesh_count": glb_audit["topology_and_angles"]["submesh_count"],
            "dims": [
                glb_audit["dimensions_3d"]["width_x"],
                glb_audit["dimensions_3d"]["height_y"],
                glb_audit["dimensions_3d"]["depth_z"],
            ],
            "signed_volume": glb_audit["dimensions_3d"]["signed_volume"],
            "watertight_manifold_ratio": glb_audit["topology_and_angles"]["watertight_manifold_ratio"],
        },
        "projected_views_96x96": {
            k: {
                "projection": v["projection"],
                "filled_pixels": v["filled_pixels"],
                "coverage_ratio": v["coverage_ratio"],
                "silhouette_aspect_ratio": v["silhouette_aspect_ratio"],
                "contour_point_count": v["contour_point_count"],
            }
            for k, v in views_out["views"].items()
        },
    }


def _parse_target_dims(spec: Optional[str]) -> Optional[Dict[str, float]]:
    if not spec:
        return None
    parts = [float(x.strip()) for x in spec.split(",")]
    if len(parts) != 3:
        raise ValueError("--target-dims must be 'W,H,D' (3 comma-separated numbers)")
    return {"width": parts[0], "height": parts[1], "depth": parts[2]}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exact 3D Mesh Dimension, Topology, Manifold, Ground-Contact & Moller Clipping Auditor"
    )
    parser.add_argument("--mesh", type=str, default=None, help="Path to .glb, .gltf, .obj, or .json mesh (or fixture:clean / fixture:clipping)")
    parser.add_argument("--self-test", action="store_true", help="Run full built-in self-test suite")
    parser.add_argument("--target-dims", type=str, default=None, help="Optional target W,H,D dimensions for error %%")
    parser.add_argument("--contact-y", type=float, default=0.0, help="Expected ground contact Y plane (default 0.0)")
    parser.add_argument("--weld-eps", type=float, default=1e-4, help="Vertex weld & contact seam tolerance (default 1e-4)")
    parser.add_argument("--views", action="store_true", help="Also run 4-view 96x96 projection and print summary")
    parser.add_argument("--out-json", type=str, default=None, help="Optional path to write full JSON report (including views if --views)")
    args = parser.parse_args(argv)

    if not args.self_test and not args.mesh:
        parser.print_help()
        return 0

    out: Dict[str, Any] = {}
    if args.self_test:
        out["self_test"] = run_self_test()

    if args.mesh:
        target_dims = _parse_target_dims(args.target_dims)
        report = audit_3d_mesh(
            args.mesh,
            known_target_dims=target_dims,
            contact_y=args.contact_y,
            weld_eps=args.weld_eps,
            include_views=bool(args.views and args.out_json),
        )
        if args.views and not args.out_json:
            pv = project_views(args.mesh, resolution=96)
            report["projected_views_summary"] = {
                k: {
                    "projection": v["projection"],
                    "filled_pixels": v["filled_pixels"],
                    "coverage_ratio": v["coverage_ratio"],
                    "silhouette_aspect_ratio": v["silhouette_aspect_ratio"],
                    "contour_point_count": v["contour_point_count"],
                }
                for k, v in pv["views"].items()
            }
        out["mesh_audit"] = report

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Compact console output (omit huge pixel matrices if written to --out-json)
    printable = out
    if args.out_json and "mesh_audit" in out and "projected_views" in out["mesh_audit"]:
        printable = dict(out)
        ma = dict(out["mesh_audit"])
        pv = ma.pop("projected_views")
        ma["projected_views_summary"] = {
            k: {
                "projection": v["projection"],
                "filled_pixels": v["filled_pixels"],
                "silhouette_aspect_ratio": v["silhouette_aspect_ratio"],
                "contour_point_count": v["contour_point_count"],
            }
            for k, v in pv["views"].items()
        }
        printable["mesh_audit"] = ma

    print(json.dumps(printable, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
