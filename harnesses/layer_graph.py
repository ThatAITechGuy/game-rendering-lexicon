#!/usr/bin/env python3
"""
Radically Flexible Insertable Multi-Layer Rendering Harness Graph.

Allows inserting arbitrary intermediate sublayers between any two stages
(Geometry -> Micro-Indentations -> Neural PBR/Anime Materials -> Lighting/GI ->
Volumetrics/Sky/Fluids -> Organic Motion/Physics -> Camera/Optics/PostFX -> Critic),
mutating parameters safely within high-craft anti-slop bounds, and running neural
surrogate optimization & shader code generation.
"""
from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from neural_engine.adaptive_controller import AdaptiveNeuralController, PARAM_SPECS, TONEMAPPERS
from neural_engine.fidelity_critic import FidelityReport, evaluate_config_fidelity


@dataclass
class LayerNode:
    layer_id: str
    stage: str
    title: str
    techniques: List[str]
    parameters: Dict[str, Any] = field(default_factory=dict)
    shader_hooks: List[str] = field(default_factory=list)
    enabled: bool = True
    is_inserted_sublayer: bool = False
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "layer_id": self.layer_id,
            "stage": self.stage,
            "title": self.title,
            "techniques": list(self.techniques),
            "parameters": dict(self.parameters),
            "shader_hooks": list(self.shader_hooks),
            "enabled": self.enabled,
            "is_inserted_sublayer": self.is_inserted_sublayer,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LayerNode":
        return cls(
            layer_id=d["layer_id"],
            stage=d["stage"],
            title=d["title"],
            techniques=list(d.get("techniques", [])),
            parameters=dict(d.get("parameters", {})),
            shader_hooks=list(d.get("shader_hooks", [])),
            enabled=bool(d.get("enabled", True)),
            is_inserted_sublayer=bool(d.get("is_inserted_sublayer", False)),
            notes=str(d.get("notes", "")),
        )


@dataclass
class RenderLayerGraph:
    harness_id: str
    scope_id: str
    name: str
    style_tier: str
    description: str
    require_character_motion: bool
    layers: List[LayerNode]
    global_params: Dict[str, Any]
    anti_slop_negatives: List[str]
    procedure_steps: List[Dict[str, str]]

    def insert_sublayer(self, after_layer_id: str, node: LayerNode) -> int:
        """Hot-insert an intermediate sublayer immediately after `after_layer_id`."""
        node.is_inserted_sublayer = True
        for idx, existing in enumerate(self.layers):
            if existing.layer_id == after_layer_id:
                self.layers.insert(idx + 1, node)
                return idx + 1
        self.layers.append(node)
        return len(self.layers) - 1

    def toggle_layer(self, layer_id: str, enabled: bool) -> bool:
        for l in self.layers:
            if l.layer_id == layer_id:
                l.enabled = enabled
                return True
        return False

    def active_techniques(self) -> List[str]:
        seen = set()
        out = []
        for l in self.layers:
            if not l.enabled:
                continue
            for t in l.techniques:
                tl = t.lower()
                if tl not in seen:
                    seen.add(tl)
                    out.append(t)
        return out

    def render_prompt_stack(self) -> str:
        parts = []
        for l in self.layers:
            if not l.enabled:
                continue
            parts.append(f"[{l.stage}: {l.title}] " + ", ".join(l.techniques))
        return " | ".join(parts)

    def render_negative_prompt(self) -> str:
        return ", ".join(self.anti_slop_negatives)

    def evaluate(
        self,
        profile: Optional[str] = None,
        sample_weights: Optional[Dict[str, float]] = None,
        allowances: Optional[Dict[str, float]] = None,
        tolerance_override: Optional[float] = None,
        novelty_distance: float = 0.0,
    ) -> FidelityReport:
        return evaluate_config_fidelity(
            params=self.global_params,
            prompt_text=self.render_prompt_stack(),
            negative_prompt=self.render_negative_prompt(),
            scope=self.scope_id,
            require_character_motion=self.require_character_motion,
            profile=profile or self.style_tier,
            sample_weights=sample_weights,
            allowances=allowances,
            tolerance_override=tolerance_override,
            novelty_distance=novelty_distance,
        )

    def mutate(self, seed: int, intensity: float = 0.25) -> "RenderLayerGraph":
        """Create a bounded, anti-slop-safe mutated copy of this harness."""
        rng = random.Random(seed)
        clone = copy.deepcopy(self)
        clone.harness_id = f"{self.harness_id}__mut_{seed}"
        for key, lo, hi, is_int in PARAM_SPECS:
            if key in clone.global_params:
                cur = float(clone.global_params[key])
                span = (hi - lo) * intensity
                nxt = max(lo, min(hi, cur + rng.uniform(-span, span)))
                clone.global_params[key] = int(round(nxt)) if is_int else round(nxt, 3)
        if rng.random() < intensity:
            clone.global_params["tonemapper"] = rng.choice(TONEMAPPERS)
        return clone

    def optimize_with_neural_controller(
        self,
        n_variations: int = 5,
        generations: int = 5,
        pop_size: int = 16,
        seed: int = 2026,
        profile: Optional[str] = None,
        sample_weights: Optional[Dict[str, float]] = None,
        allowances: Optional[Dict[str, float]] = None,
        diverse_weight_sampling: bool = True,
    ) -> Dict[str, Any]:
        ctrl = AdaptiveNeuralController(scope=self.scope_id, seed=seed, profile=profile or self.style_tier)
        return ctrl.optimize_variations(
            base_params=self.global_params,
            prompt_text=self.render_prompt_stack(),
            negative_prompt=self.render_negative_prompt(),
            n_variations=n_variations,
            generations=generations,
            pop_size=pop_size,
            require_character_motion=self.require_character_motion,
            profile=profile or self.style_tier,
            sample_weights=sample_weights,
            allowances=allowances,
            diverse_weight_sampling=diverse_weight_sampling,
        )

    def to_dict(self) -> dict:
        rep = self.evaluate()
        return {
            "harness_id": self.harness_id,
            "scope_id": self.scope_id,
            "name": self.name,
            "style_tier": self.style_tier,
            "description": self.description,
            "require_character_motion": self.require_character_motion,
            "layer_count": len(self.layers),
            "layers": [l.to_dict() for l in self.layers],
            "global_params": dict(self.global_params),
            "anti_slop_negatives": list(self.anti_slop_negatives),
            "procedure_steps": list(self.procedure_steps),
            "baseline_fidelity": rep.to_dict(),
        }
