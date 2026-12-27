# Architecture, Weighted Scoring Engine, 7-Axis Variations & Reusable Agent Skills

This repository unites a **2,918-term verified video game rendering lexicon** with an **executable, zero-dependency AI/ML multi-layer harness engine**, a **7-axis composable variation generator**, a **unique profile-weighted allowance scoring critic**, and a **live WebGL2 shader & lighting workbench**.

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    A["11-Domain Lexicon<br/>2,918 Verified Terms"] --> B["Semantic Synonym Graph<br/>239 Clusters + 7 Style Tiers"]
    B --> C["Insertable RenderLayerGraph<br/>11 Scope Harnesses + Compose"]
    D["Dynamic Lighting (10 Rigs)<br/>BG Noise (8) + FG Noise (7)"] --> C
    E["7-Axis Variation Matrix<br/>12 Worlds x 10 Cameras + JSON Recipes"] --> C
    C --> F["Unique Weighted Scoring Critic<br/>6 Profiles + Sample Weights + Allowances"]
    F --> G["Adaptive Neural Controller<br/>Online SIREN Surrogate + Weight Lenses"]
    G --> H["Outputs: 7 Engine Prompts,<br/>GLSL, PyTorch Colab, 11 Procedures,<br/>52-Variation Catalog, WebGL2 Workbench"]
```

---

## 2. Unique Profile-Weighted, Allowance-Aware Scoring Engine (`neural_engine/fidelity_critic.py`)

Rather than enforcing a rigid one-size-fits-all CG rubric that punishes authentic photographic blur, moody fog, or stylized balance, the critic evaluates **7 dimensions** (`anti_slop_compliance`, `fractal_complexity`, `geometric_density`, `organic_motion_anti_robotic`, `material_micro_fidelity`, `lighting_atmosphere_optics`, `bg_fg_composition_optics`) through **6 customizable scoring profiles**:

| Scoring Profile | Primary Emphasis | Fidelity Allowance & Creative Band | Hard Anti-Slop Floor |
|---|---|---|---|
| `unreal_engine_hyperreal` | Nanite density, Substrate micro-surface, Lumen/MegaLights GI | Pass `80.0`, Allowance `±7.0`, Min Dim `60.0` | Octaves `>=5`, Subdiv `>=3`, Zero slop |
| `real_video_cinema` | ARRI/Venice camera optics, natural exposure, bokeh & BG/FG separation | Pass `78.0`, Allowance `±9.0` (+9 fractal / +8 geo allowance for authentic soft-lens & haze) | Octaves `>=4`, Zero CG-plastic/blocky slop |
| `hyperreal_digital_human` | FACS/micro-expressions, dual-lobe skin SSS, cornea optics | Pass `80.0`, Allowance `±7.5` (+9 fractal allowance for creamy portrait bokeh) | Secondary physics `>=2`, Motion `>=0.45` |
| `high_craft_vtuber_anime` | Non-robotic VBridger/SpringBone physics, SDF face shadow, angel-ring hair | Pass `79.0`, Allowance `±8.0` (+11 stylized surface allowance) | Secondary physics `>=2`, Zero blocky/flat cel |
| `realtime_webgpu_interactive` | 60–120fps WebGPU craft, compression/specular AA, clean stability | Pass `76.0`, Allowance `±8.5`, Min Dim `54.0` | Octaves `>=5`, Zero aliasing/blocky slop |
| `creative_explorer_flexible` | Moody, foggy, chiaroscuro, storm & experimental high-craft worlds | Pass `74.0`, Allowance `±12.0`, Boosted Novelty Bonus (up to `+7.5`) | Octaves `>=4`, Zero robotic/low-poly slop |

### Custom Sample Weights & 3-Tier Passing Grades
- Pass custom `--sample-weights` (or `custom_weights` in JSON recipes) to re-weight any subset of dimensions dynamically.
- **Grades:**
  - `PLATINUM_CRAFT` (`>=92` overall, high floor across all dimensions, `0` hard rejections)
  - `GOLD_PASS` (`>= profile pass_threshold`, `0` hard rejections)
  - `SILVER_ALLOWED_WITHIN_TOLERANCE` (within `pass_threshold - tolerance_band`, `0` hard rejections — intentional creative trade-offs accepted with transparent notes)
  - `REJECTED_ANTI_SLOP` / `REJECTED_BELOW_TOLERANCE` (hard rejection on low-poly, flat plastic, or robotic rigs)

---

## 3. Handling Noisy Backgrounds, Noisy Foregrounds & Lighting (`harnesses/scene_composition_lighting.py`)

- **10 Dynamic Lighting Rigs:** Studio Beauty 3-Point, Golden Hour Low-Sun Rim, Tokyo Neon Rain Split Cyan/Magenta, Rembrandt Chiaroscuro Raking Sculpt, Overcast Diffused Softbox, Moonlit Bioluminescent Caustics, Cyber Prism Thin-Film Spectral, Storm Front + Grazing Lightning Flash, Sakura Pastel Backlit, Candlelit 2100K Amber & Indigo Shadow.
- **8 Background / Noisy-Background Controls:** Physical Shallow-DoF Bokeh (`f/1.6`), Rayleigh/Mie Atmospheric Depth Veil, Depth-Gated Anisotropic Kuwahara / Bilateral Background Calm, Karis Firefly + STBN Spatiotemporal Stabilization, Hair-Strand Alpha Matting + Light-Wrap, Complementary Chromatic/Value Hierarchy Compression, Contact-Shadow Grounding, and 4-Band Multi-Plane Parallax Staging.
- **7 Foreground / Noisy-Foreground Controls:** Clean Unobstructed Optics, Soft Near-Field Bokeh Petals/Rain (with **Focal Safe-Zone Landmark Exclusion**), Lower-Frame Atmospheric Mist Wisps, Margin-Biased Glass Raindrop Refraction, **Noisy-FG Auto-Clamping** (safe-zone repulsion + alpha/Karis luma clamping + TAA reactive masks), Corner Silhouette Framing, and Depth-Faded Soft Particles.

---

## 4. Reusable Antigravity / AI Agent Skill (`.agents/skills/game-rendering-harnesses/SKILL.md`)

This repository ships an auto-discoverable Antigravity workspace skill at [`.agents/skills/game-rendering-harnesses/SKILL.md`](../.agents/skills/game-rendering-harnesses/SKILL.md). Any Antigravity agent (or compatible AI coding assistant) working inside a clone of this repo automatically discovers the skill's procedures, CLI commands, and non-negotiable anti-slop verification standards.

---

## 5. Extending with Custom JSON Recipes & Hot-Inserted Sublayers

Create any JSON file following [`variations/sample_custom_recipe.json`](../variations/sample_custom_recipe.json) to lock/sweep worlds, cameras, lighting rigs, BG/FG noise controls, custom sample weights, allowances, and hot-inserted intermediate sublayers, then run:

```bash
PYTHONPATH=. python3 harnesses/variation_matrix.py --recipe variations/sample_custom_recipe.json
```
