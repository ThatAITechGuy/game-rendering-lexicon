# UE5.5+ Hyper-Real Architectural, Product & Photogrammetry Harness Fork

> **Forked From:** `ThatAITechGuy/game-rendering-lexicon` · **License:** MIT (Free, Zero Dependencies) · **Verified:** `2026-12-27`
> **Measured Passing Variations:** `8/8` · **Weighted Score Range:** `100.0–100.0/100` (mean `100.0`)

## Practical Use & Immediate Action

Architectural visualization teams, 3D real-estate studios, and product designers can run this MIT recipe offline in Python 3 to generate 8 verified UE5.5+ Nanite/Substrate/Lumen specifications enforcing >=8-octave micro-detail, stochastic hex-tiling, Toksvig Specular AA, and ACES 2.0 color mastering.

## Run This Fork Locally (Zero External Dependencies)

```bash
PYTHONPATH=. python3 harnesses/variation_matrix.py --recipe forks/fork_ue5_nanite_lumen_architectural_pbr.json
```

## Custom Sample Weights, Fidelity Allowances & Hot-Inserted Sublayer

- **Scoring Profiles:** `unreal_engine_hyperreal, realtime_webgpu_interactive`
- **Custom Sample Weights:** `{"geometric_density": 0.25, "fractal_complexity": 0.23, "material_micro_fidelity": 0.22, "lighting_atmosphere_optics": 0.16}`
- **Per-Dimension Allowances:** `{"organic_motion_anti_robotic": 6.0, "bg_fg_composition_optics": 7.0}` · **Creative Tolerance Band:** `±7.0`
- **Hot-Inserted Sublayer:** `L02B_HEX_ANTI_TILE` — **Zero-Tiling Stochastic Hex Blend & Nanite Micro-Displacement** (`Stochastic Hex-Tiling, Histogram-Preserving Blending, Nanite Displacement, Toksvig Specular AA`)

## Verified Generated Variations (`8/8` Passing)

| ID | World | Camera & Lens | Lighting Rig | BG Noise Control | FG Noise Control | Grade | Score |
|---|---|---|---|---|---|---|---:|
| `UE55-01` | **Volcanic Basalt Rain Canyon & Carved Monoliths** | IMAX 65mm Large Format · 40mm Epic Vista | Rembrandt Chiaroscuro Raking Sculpt | Contact-Shadow & Colored Bounce Environmental Grounding | Clean Unobstructed Hero Optics | `PLATINUM_CRAFT` | **100.0** |
| `UE55-02` | **Open Storm Ocean, Nubis Supercell & Underwater Caustics** | Cinema FPV Chase Drone · 20mm Stabilized Flow | Golden Hour Low-Sun Rim & God Rays | Aerial Perspective & Directional Froxel Depth Veil | Audio/Beat-Reactive Soft Volumetric Motes & Depth Fade | `PLATINUM_CRAFT` | **100.0** |
| `UE55-03` | **Alpine Snow Glacier Peaks & Wind-Driven Powder** | RED V-RAPTOR 8K VV · 24mm Wide Kinetic Cinema | Storm Front Overcast + Grazing Lightning Flash | Physical Shallow-DoF Optical Bokeh Separation | Clean Unobstructed Hero Optics | `PLATINUM_CRAFT` | **100.0** |
| `UE55-04` | **Volcanic Magma River & Incandescent Ember Cavern** | 100mm Macro Lookdev · Micro-Indentation & Glint Lens | Overcast Diffused Sky-Dome Softbox | Chromatic & Value Hierarchy Subject Isolation | Audio/Beat-Reactive Soft Volumetric Motes & Depth Fade | `PLATINUM_CRAFT` | **100.0** |
| `UE55-05` | **Volcanic Basalt Rain Canyon & Carved Monoliths** | 100mm Macro Lookdev · Micro-Indentation & Glint Lens | Golden Hour Low-Sun Rim & God Rays | Contact-Shadow & Colored Bounce Environmental Grounding | Low-Frequency Atmospheric Foreground Mist Wisps | `PLATINUM_CRAFT` | **100.0** |
| `UE55-06` | **Open Storm Ocean, Nubis Supercell & Underwater Caustics** | IMAX 65mm Large Format · 40mm Epic Vista | Storm Front Overcast + Grazing Lightning Flash | Aerial Perspective & Directional Froxel Depth Veil | Architectural / Botanical Silhouette Edge Framing | `PLATINUM_CRAFT` | **100.0** |
| `UE55-07` | **Alpine Snow Glacier Peaks & Wind-Driven Powder** | Cinema FPV Chase Drone · 20mm Stabilized Flow | Overcast Diffused Sky-Dome Softbox | Physical Shallow-DoF Optical Bokeh Separation | Low-Frequency Atmospheric Foreground Mist Wisps | `PLATINUM_CRAFT` | **100.0** |
| `UE55-08` | **Volcanic Magma River & Incandescent Ember Cavern** | RED V-RAPTOR 8K VV · 24mm Wide Kinetic Cinema | Rembrandt Chiaroscuro Raking Sculpt | Chromatic & Value Hierarchy Subject Isolation | Architectural / Botanical Silhouette Edge Framing | `PLATINUM_CRAFT` | **100.0** |

## Re-Fork & Submit Your Own Mutation to Teleion Intel

1. Copy and edit `forks/fork_ue5_nanite_lumen_architectural_pbr.json` (adjust `worlds`, `cameras`, `lightings`, `bg_controls`, `fg_controls`, `custom_weights`, `custom_allowances`, or `custom_sublayers`).
2. Run `PYTHONPATH=. python3 harnesses/fork_mutator.py --owner YOUR_GITHUB_USER --check` to score your mutated bits on `POST https://intel.teleionlabs.com/bits/check` (no API key needed, nothing saved) and get instant 7-dimension feedback.
3. Push your fork to public GitHub and register your self-hosted feed via `POST https://intel.teleionlabs.com/feeds` (`{"repository": "YOUR_GITHUB_USER/game-rendering-lexicon"}`) or submit individual related bits with `connections` via `POST https://intel.teleionlabs.com/bits`.
