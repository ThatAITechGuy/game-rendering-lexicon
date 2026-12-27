# Public Harness Forks, Mutations & Teleion Intel Feed (`forks/`)

Each fork below is a runnable, MIT-licensed mutation of the 11-domain rendering harness suite with custom sample weights, creative fidelity allowances, hot-inserted sublayers, and typed Teleion Intel graph connections (`built_on`, `compatible_with`, `alternative_to`).

| Fork | Verified Variations | Mean Weighted Score | Recipe JSON | Public Spec |
|---|---:|---:|---|---|
| **fork_real_video_35mm_cinema_optics** | `8/8` | **100.0** | [`fork_real_video_35mm_cinema_optics.json`](fork_real_video_35mm_cinema_optics.json) | [`fork_real_video_35mm_cinema_optics.md`](fork_real_video_35mm_cinema_optics.md) |
| **fork_ue5_nanite_lumen_architectural_pbr** | `8/8` | **100.0** | [`fork_ue5_nanite_lumen_architectural_pbr.json`](fork_ue5_nanite_lumen_architectural_pbr.json) | [`fork_ue5_nanite_lumen_architectural_pbr.md`](fork_ue5_nanite_lumen_architectural_pbr.md) |
| **fork_noisy_bg_fg_stabilizer_kit** | `8/8` | **100.0** | [`fork_noisy_bg_fg_stabilizer_kit.json`](fork_noisy_bg_fg_stabilizer_kit.json) | [`fork_noisy_bg_fg_stabilizer_kit.md`](fork_noisy_bg_fg_stabilizer_kit.md) |
| **fork_anti_robotic_vtuber_broadcast_rig** | `8/8` | **100.0** | [`fork_anti_robotic_vtuber_broadcast_rig.json`](fork_anti_robotic_vtuber_broadcast_rig.json) | [`fork_anti_robotic_vtuber_broadcast_rig.md`](fork_anti_robotic_vtuber_broadcast_rig.md) |

## Self-Hosted Teleion Intel Feed
- Raw JSONL feed: `graph/items.jsonl` (`4` fork bits, `8` typed edges)
- Validate any mutated fork with zero auth & instant 7-dimension feedback: `PYTHONPATH=. python3 harnesses/fork_mutator.py --check`
