# Teleion 9-Axis Real-Reference Metrology & Closed-Loop Benchmark Report

- **Generated (UTC):** `2026-12-27T23:24:59.221528+00:00`
- **Engine:** Pure Python 3 Stdlib (`photo_video_metrology` + `mesh_3d_clipping_and_geometry` + `live_threejs_probe` + `reference_comparator_and_loop`)
- **Sibling 3D Mesh Engine Bound:** `True`
- **Live Three.js Probe Mode:** `live_chrome_metal`

## 1. Benchmark Pairs Summary (Pairs A–E)

| Pair | Mode | Overall Score | Raw Score | Grade | Passed | Key Measured Signals |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| **PairA_Arch** | `geometry_locked_remix` | **74.89** | 68.56 | `SILVER_WITHIN_ALLOWANCE` | PASS | EOH=0.9980, Δtilt=0.16° |
| **PairB_GT_128cm** | `geometry_locked_remix` | **87.96** | 82.09 | `GOLD_PASS` | PASS | EOH=0.9982, Δtilt=0.06°, metric_err=0.5mm |
| **PairC_Portrait** | `geometry_locked_remix` | **80.33** | 73.43 | `SILVER_WITHIN_ALLOWANCE` | PASS | EOH=0.9977, Δtilt=3.70° |
| **PairD_VideoMP4** | `video_temporal_qa` | **80.33** | 72.77 | `GOLD_PASS` | PASS | EOH=0.9569, Δtilt=0.71°, vid_stab=0.417 |
| **PairE_3DMesh** | `3d_mesh_blueprint` | **100.00** | 100.00 | `PLATINUM_PASS` | PASS | EOH=1.0000, Δtilt=0.00°, metric_err=0.0mm, clips=0 |

## 2. Detailed 9-Axis Matrix

| Axis | PairA_Arch | PairB_GT_128cm | PairC_Portrait | PairD_VideoMP4 | PairE_3DMesh |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `height_width_proportions` | 73.5 | 86.2 | 75.0 | 80.5 | 100.0 |
| `vertex_contour_complexity` | 72.2 | 87.1 | 95.2 | 87.4 | 100.0 |
| `angles_and_orientation` | 89.1 | 98.4 | 86.9 | 95.9 | 100.0 |
| `feature_distances_and_scale` | 49.0 | 63.6 | 46.0 | 65.8 | 100.0 |
| `overlap_clipping_and_contact` | 71.1 | 86.3 | 94.5 | 92.7 | 100.0 |
| `texture_glcm_microsurface` | 84.5 | 99.2 | 97.5 | 74.9 | 100.0 |
| `spectral_1f_beta_richness` | 77.5 | 100.0 | 64.5 | 86.6 | 100.0 |
| `oklab_material_and_lighting` | 100.0 | 100.0 | 96.3 | 72.2 | 100.0 |
| `temporal_video_motion` | N/A | N/A | N/A | 74.0 | N/A |

## 3. Closed-Loop Pass 1 → Pass 4 Auto-Refinement & Atomic Rollback Proof

- **Monotonic Climb (`PASS_1 < PASS_2 < PASS_3 < PASS_4`):** `PASS`
- **Score Trajectory:** `60.61 -> 72.83 -> 88.78 -> 100.00` (**`+39.39` pts**)
- **Injected Regression Mutation Test:** Mutated score `72.99` (clips=`222`) -> **`ATOMIC_ROLLBACK`** -> Restored `100.00` (`rollback_passed=True`)

| Pass | Overall Score | Grade | Clipping Pairs | Max Penetration (m) | Ground Gap (m) | Triangles | Top Prescriptions Issued |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| Pass 1 | **60.61** | `HARD_BLOCK` | 74 | 0.1550 | 0.0473 | 224 | `push_clipping_submesh_xyz, seat_ground_contact_dy, scale_width_factor, adjust_camera_roll_deg, reshape_taper_bands` |
| Pass 2 | **72.83** | `NEEDS_ADJUSTMENT` | 0 | 0.0000 | -0.0525 | 224 | `seat_ground_contact_dy, scale_width_factor, adjust_camera_roll_deg, reshape_taper_bands, increase_subdivision_pass` |
| Pass 3 | **88.78** | `GOLD_PASS` | 0 | 0.0000 | 0.0000 | 640 | `scale_width_factor, reshape_taper_bands` |
| Pass 4 | **100.00** | `PLATINUM_PASS` | 0 | 0.0000 | 0.0000 | 1312 | `none` |

## 4. Live Three.js Probe & Real 3D Model Audit

- **Three.js `ue5_wet_basalt`** (`live_chrome_metal`): `hooked=True`, `meshes=20`, `tris=181280`, `gl_tris=181280`, `console_errors=0`
- **Three.js `bronze_sunset_gt`** (`live_chrome_metal`): `hooked=True`, `meshes=81`, `tris=82264`, `gl_tris=82264`, `console_errors=0`
- **3D Model `fixture_clean_watertight`** (`mesh_3d_clipping_and_geometry.audit_3d_mesh`): `{"total_vertices": 476, "total_triangles": 916, "clipping_pair_count": 0, "max_penetration_depth": 0.0, "ground_contact_gap": 0.0, "watertight_manifold_ratio": 1.0, "pass_clipping_and_contact": true}`
- **3D Model `fixture_clipping_floating`** (`mesh_3d_clipping_and_geometry.audit_3d_mesh`): `{"total_vertices": 476, "total_triangles": 916, "clipping_pair_count": 138, "max_penetration_depth": 0.4, "ground_contact_gap": 0.25, "watertight_manifold_ratio": 1.0, "pass_clipping_and_contact": false}`
- **3D Model `Barrel_01_1k.gltf`** (`mesh_3d_clipping_and_geometry.audit_3d_mesh`): `{"total_vertices": 2052, "total_triangles": 2682, "width_x": 0.563035, "height_y": 0.88, "depth_z": 0.563035, "clipping_pair_count": 0, "max_penetration_depth": 0.000214, "ground_contact_gap": -0.006614, "watertight_manifold_ratio": 0.99109`
- **3D Model `Lantern_01_1k.gltf`** (`mesh_3d_clipping_and_geometry.audit_3d_mesh`): `{"total_vertices": 20670, "total_triangles": 33902, "width_x": 0.122086, "height_y": 0.294247, "depth_z": 0.097183, "clipping_pair_count": 0, "max_penetration_depth": 0.003012, "ground_contact_gap": 0.0, "watertight_manifold_ratio": 0.9899}`

## 5. Multi-Source Real-Reference Inventory

```json
{
  "cached_nasa_wikimedia_photos": 20,
  "capstone_master_plates": 6,
  "capstone_remixes": 6,
  "rendered_videos": 3,
  "local_3d_models": 8,
  "threejs_studios": 3
}
```

## 6. Generated Artifacts

- `metrology_harness/metrology_report.json`
- `metrology_harness/METROLOGY_BENCHMARK_REPORT.md`
- `metrology_harness/metrology_diff_plate.svg`
- `metrology_harness/metrology_ledger.jsonl`
