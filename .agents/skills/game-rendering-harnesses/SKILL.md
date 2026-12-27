---
name: game-rendering-harnesses
description: >-
  Operate and extend the 11-Domain Video Game Rendering Lexicon (2,918 terms),
  239-cluster Semantic Synonym Engine, 7-Axis Composable Variation Matrix
  (UE5.5 Hyper-Real, Real-Video 35mm Cinema, 10 Lighting Rigs, 8 Noisy-BG &
  7 Noisy-FG Controls), Profile-Weighted Allowance Fidelity Critic, Trainable
  SIREN Neural Appearance MLP, and Live WebGL2 Workbench. Use when generating
  hyper-real Unreal Engine, live-action real-video, or anti-robotic VTuber
  multi-layer rendering harnesses, prompts, shaders, or variations.
---

# High-Craft Multi-Layer Rendering Harnesses, Variation Matrix & Weighted Scoring Skill

Operate the zero-dependency Python + WebGL2 suite in `game-rendering-lexicon` to synthesize high-craft, anti-robotic, anti-low-poly rendering specifications, shader fields, lighting/composition variations, and executable procedures across 11 industry domains.

## Core Capabilities & Modules

1. **2,918-Term Verified Lexicon (11 Domains):**
   - `build_lexicon.py` compiles `data/domain_01..11.json` -> `game_rendering_lexicon.{json,csv}`, `GAME_RENDERING_MASTER_INDEX.md`, `domains/01..11_*.md`, and offline interactive `Open.html`.
   - `search.py` provides instant CLI term lookup and comma-separated prompt-pack generation.
2. **239-Cluster Semantic Synonym & Style-Transfer Engine (`engine/`):**
   - `engine/build_synonyms.py` builds `engine/synonyms.json` linked to all 2,918 lexicon entries across 7 style tiers led by `unreal_engine_hyperreal` and `real_video_cinema`.
   - `engine/synonym_engine.py` runs BM25 + multi-hop concept graph traversal (`depth=1..3`) and multi-tier variation generation.
3. **Unique Profile-Weighted, Allowance-Aware Scoring & Neural Engine (`neural_engine/`):**
   - `neural_engine/fidelity_critic.py` scores configs across 7 dimensions using 6 style profiles (`unreal_engine_hyperreal`, `real_video_cinema`, `hyperreal_digital_human`, `high_craft_vtuber_anime`, `realtime_webgpu_interactive`, `creative_explorer_flexible`), custom `sample_weights`, per-dimension `allowances`, creative `tolerance_band`, and `novelty_bonus` while enforcing non-negotiable anti-slop hard rejections (low-poly, blocky, flat-shaded plastic, robotic stiff rigs).
   - `neural_engine/adaptive_controller.py` trains an online SIREN surrogate MLP and samples diverse sample-weight lenses so every variation batch explores genuinely distinct visual priorities.
   - `neural_engine/neural_field_mlp.py` trains pure-Python SIREN/Fourier MLPs with zero-disruption hot-insertable residual sublayers (`insert_residual_sublayer()`), weight-space style blending, WebGL2 GLSL shader export, and PyTorch/CUDA Colab trainer export.
4. **11 Insertable-Layer Scope Harnesses, Lighting/BG/FG Control & 7-Axis Variation Matrix (`harnesses/`):**
   - `harnesses/layer_graph.py` & `harnesses/scope_harnesses.py` implement all 11 scope harnesses + cross-scope `compose_scopes()` with arbitrary intermediate sublayer hot-insertion.
   - `harnesses/scene_composition_lighting.py` provides 10 dynamic lighting rigs × 8 noisy-background separation/stabilization modes × 7 noisy-foreground & focal safe-zone controls.
   - `harnesses/variation_matrix.py` sweeps 7 lockable axes (`12 Worlds × 10 Cameras × 10 Lighting Rigs × 8 BG Controls × 7 FG Controls × 7 Style Tiers × 6 Scoring Profiles`) and executes arbitrary custom JSON recipes (`--recipe`).
5. **Multi-Engine Prompt Studio & Live WebGL2 Workbench:**
   - `prompts/prompt_studio.py` emits prompts across 7 engines (`threejs_webgpu_glsl`, `unreal_engine_5`, `real_video_camera_live_action`, `blender_cycles_eevee`, `vtuber_vrm_live2d`, `comfyui_controlnet_diffusion`, `agent_code_harness_spec`) plus 11 executable Markdown procedure books (`procedures/procedure_01..11.md`).
   - `Workbench.html` renders 5 continuous WebGL2 presets (Real-Video Rain Highway, UE5.5 Basalt POM, UE5.5 Sunset Sky & Ocean, Real-Video Fernwater Creek, High-Craft VTuber Portrait) with live lighting, BG/FG noise control, and weighted allowance scoring.

## Standard Workflows

```bash
# Search lexicon or expand concepts with multi-hop synonyms
python3 search.py --domain 06 "caustics"
PYTHONPATH=. python3 engine/synonym_engine.py "real video rainy highway noisy background" --tier real_video_cinema

# Generate custom multi-engine prompt + weighted neural & Lighting/BG/FG variations
PYTHONPATH=. python3 prompts/prompt_studio.py \
  --idea "Unreal Engine 5.5 volcanic basalt canyon with wet rain puddles and crepuscular rays" \
  --scopes 02,03,06 --tier unreal_engine_hyperreal --profile unreal_engine_hyperreal \
  --lighting rembrandt_chiaroscuro --bg-control atmospheric_depth_veil --fg-control glass_raindrop_refraction \
  --sample-weights "lighting_atmosphere_optics=0.28,geometric_density=0.24" --variations 6 --lbf-variations 12

# Run a custom 7-axis JSON recipe (lock any worlds/cameras/lights, customize weights & sublayers)
PYTHONPATH=. python3 harnesses/variation_matrix.py --recipe variations/sample_custom_recipe.json

# Regenerate all packs, 52-variation catalog, and run the complete verification test suite
python3 -W error build_lexicon.py
PYTHONPATH=. python3 engine/build_synonyms.py
PYTHONPATH=. python3 prompts/prompt_studio.py --generate-all-packs
PYTHONPATH=. python3 harnesses/variation_matrix.py --generate-catalog
PYTHONPATH=. python3 tests/test_suite.py
```

## Non-Negotiable Quality Standards

- Always verify changes with `PYTHONPATH=. python3 tests/test_suite.py` and `node --check` on inline HTML scripts.
- Never allow robotic stiff rigging, blocky low-poly primitives, single-octave low-fractal noise, or unfiltered foreground clutter blocking focal landmarks to pass the critic.
- When running real-video or moody atmospheric shots, choose `real_video_cinema` or `creative_explorer_flexible` scoring profiles (or custom `sample_weights` + `allowances`) rather than forcing uniform CG sharpness.
