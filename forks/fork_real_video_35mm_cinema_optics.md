# Real-Video 35mm Live-Action Cinema & Handheld Optics Harness Fork

> **Forked From:** `ThatAITechGuy/game-rendering-lexicon` · **License:** MIT (Free, Zero Dependencies) · **Verified:** `2026-12-27`
> **Measured Passing Variations:** `8/8` · **Weighted Score Range:** `100.0–100.0/100` (mean `100.0`)

## Practical Use & Immediate Action

Video agencies, real-estate tour producers, automotive channels, and solo creators can run this MIT JSON recipe immediately on Python 3 (zero paid dependencies, zero cloud lock-in) to emit 8 scored camera/lighting/BG-FG prompt packs targeting ARRI Alexa 35 LogC4, Sony Venice 2, and handheld 35mm documentary setups.

## Run This Fork Locally (Zero External Dependencies)

```bash
PYTHONPATH=. python3 harnesses/variation_matrix.py --recipe forks/fork_real_video_35mm_cinema_optics.json
```

## Custom Sample Weights, Fidelity Allowances & Hot-Inserted Sublayer

- **Scoring Profiles:** `real_video_cinema, creative_explorer_flexible`
- **Custom Sample Weights:** `{"lighting_atmosphere_optics": 0.28, "bg_fg_composition_optics": 0.24, "organic_motion_anti_robotic": 0.18, "material_micro_fidelity": 0.16}`
- **Per-Dimension Allowances:** `{"fractal_complexity": 9.0, "geometric_density": 8.0, "bg_fg_composition_optics": 6.0}` · **Creative Tolerance Band:** `±10.0`
- **Hot-Inserted Sublayer:** `L06D_REAL_VIDEO_GATE` — **Real-Video 35mm Halation, Breathing & Imperfect Exposure Gate** (`ARRI LogC4 Natural Roll-Off, Subtle Red-Fringe Film Halation, Authentic Organic 35mm Grain, Handheld Micro-Breathing`)

## Verified Generated Variations (`8/8` Passing)

| ID | World | Camera & Lens | Lighting Rig | BG Noise Control | FG Noise Control | Grade | Score |
|---|---|---|---|---|---|---|---:|
| `RV35-01` | **Wet Night Highway & Rain-Soaked Race Circuit** | ARRI Alexa 35 · 35mm Anamorphic Prime (f/2.0) | Golden Hour Low-Sun Rim & God Rays | Aerial Perspective & Directional Froxel Depth Veil | Camera Lens / Window Glass Raindrop Refraction | `PLATINUM_CRAFT` | **100.0** |
| `RV35-02` | **Fernwater Living Mountain Creek & Swaying Canopy** | Vintage Kodak Vision3 16mm · Warm Halation & Soft Gate | Overcast Diffused Sky-Dome Softbox | Physical Shallow-DoF Optical Bokeh Separation | Noisy Foreground Stress-Test -> Safe-Zone + Alpha/Luma Auto-Clamping | `PLATINUM_CRAFT` | **100.0** |
| `RV35-03` | **Tokyo Backstreet Neon Rain & Steam Vents** | Sony Venice 2 · 50mm f/1.4 Master Portrait | Tokyo Neon Rain Split-Color Night | Contact-Shadow & Colored Bounce Environmental Grounding | Camera Lens / Window Glass Raindrop Refraction | `PLATINUM_CRAFT` | **100.0** |
| `RV35-04` | **Misty Old-Growth Redwood Forest & Crepuscular Shafts** | Handheld 35mm Documentary Cinema · Natural Imperfection | Intimate Candlelit Amber & Deep Indigo Shadow | Noisy Background Stress-Test -> Karis + STBN + Bilateral De-Clutter | Noisy Foreground Stress-Test -> Safe-Zone + Alpha/Luma Auto-Clamping | `PLATINUM_CRAFT` | **100.0** |
| `RV35-05` | **Wet Night Highway & Rain-Soaked Race Circuit** | Handheld 35mm Documentary Cinema · Natural Imperfection | Overcast Diffused Sky-Dome Softbox | Aerial Perspective & Directional Froxel Depth Veil | Low-Frequency Atmospheric Foreground Mist Wisps | `PLATINUM_CRAFT` | **100.0** |
| `RV35-06` | **Fernwater Living Mountain Creek & Swaying Canopy** | ARRI Alexa 35 · 35mm Anamorphic Prime (f/2.0) | Tokyo Neon Rain Split-Color Night | Physical Shallow-DoF Optical Bokeh Separation | Clean Unobstructed Hero Optics | `PLATINUM_CRAFT` | **100.0** |
| `RV35-07` | **Tokyo Backstreet Neon Rain & Steam Vents** | Vintage Kodak Vision3 16mm · Warm Halation & Soft Gate | Intimate Candlelit Amber & Deep Indigo Shadow | Contact-Shadow & Colored Bounce Environmental Grounding | Low-Frequency Atmospheric Foreground Mist Wisps | `PLATINUM_CRAFT` | **100.0** |
| `RV35-08` | **Misty Old-Growth Redwood Forest & Crepuscular Shafts** | Sony Venice 2 · 50mm f/1.4 Master Portrait | Golden Hour Low-Sun Rim & God Rays | Noisy Background Stress-Test -> Karis + STBN + Bilateral De-Clutter | Clean Unobstructed Hero Optics | `PLATINUM_CRAFT` | **100.0** |

## Re-Fork & Submit Your Own Mutation to Teleion Intel

1. Copy and edit `forks/fork_real_video_35mm_cinema_optics.json` (adjust `worlds`, `cameras`, `lightings`, `bg_controls`, `fg_controls`, `custom_weights`, `custom_allowances`, or `custom_sublayers`).
2. Run `PYTHONPATH=. python3 harnesses/fork_mutator.py --owner YOUR_GITHUB_USER --check` to score your mutated bits on `POST https://intel.teleionlabs.com/bits/check` (no API key needed, nothing saved) and get instant 7-dimension feedback.
3. Push your fork to public GitHub and register your self-hosted feed via `POST https://intel.teleionlabs.com/feeds` (`{"repository": "YOUR_GITHUB_USER/game-rendering-lexicon"}`) or submit individual related bits with `connections` via `POST https://intel.teleionlabs.com/bits`.
