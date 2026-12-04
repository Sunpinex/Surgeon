"""Capability-scoped tool declarations shared by local and SDK controllers."""
from __future__ import annotations

import math

from .analysis_script import MAX_SCRIPT_LENGTH


def obj(fields, required=()):
    return {"type": "object", "properties": fields, "required": list(required),
            "additionalProperties": False}


def enum(*values):
    return {"type": "string", "enum": list(values)}


def arr(items, hi=32):
    return {"type": "array", "items": items, "minItems": 1, "maxItems": hi}


NAME = {"type": "string", "minLength": 1, "maxLength": 128}
LAYER = {"type": "string", "minLength": 1, "maxLength": 110}
NUMBER = {"type": "number"}
INTEGER = {"type": "integer"}
IDS = arr({"type": "integer", "minimum": 0}, 64)
REPAIR_CAPS = {"L1_ablate": "weight_delta", "L1_kv_inject": "weight_delta",
               "L1_tau_norm": "row_scale", "L2_lora": "lora", "L2_residual": "residual",
               "L3_clamp": "activation_clamp", "L3_guard": "cartesian"}


def schemas(profile):
    caps = set(profile.get("capabilities", []))
    result = {}

    def add(name, description, fields, required):
        note = {"type": "string", "minLength": 1, "maxLength": 500}
        fields = {**fields, "hypothesis": note, "expected": note}
        result[name] = {"type": "function", "function": {"name": name, "description": description,
                        "parameters": obj(fields, required)}}

    selectors = {"query_ids": IDS, "split": enum("support", "golden"), "save_handle": NAME}
    if "grad_attribution" in caps:
        add("run_grad_attribution", "Local log-MSE gradients, numeric summaries and tensor handles; support only.",
            {**selectors, "split": enum("support")}, ["query_ids", "save_handle"])
    if "hook_activations" in caps:
        add("run_forward_and_hook", "Capture activations at named model layers on support or golden.",
            {**selectors, "layers": arr(LAYER, 4)}, ["query_ids", "layers", "save_handle"])
    if "counterfactual_probe" in caps:
        add("run_counterfactual_probe", "Measure a controlled feature perturbation on support rows.",
            {"query_ids": IDS, "probe_type": enum("monotonicity", "pg_sensitivity",
             "join_extrapolation", "upper_bound"), "delta": {"type": "number", "minimum": 0.00001,
             "maximum": 1}}, ["query_ids", "probe_type"])
    if "grad_attribution" in caps or "hook_activations" in caps:
        add("run_analysis_script", "Analyze only the supplied tensor handles locally. Provide either a named "
            "operation or a Python script using STORE[handle], assignments, slicing, and arithmetic. "
            "Use np.mean/std/sum/min/max, np.corrcoef, np.linalg.svd, or corresponding approved torch "
            "operations on torch.as_tensor values. Print scalar or short summary statistics.",
            {"operation": enum("summary", "correlation", "svd", "paired_svd"),
             "code": {"type": "string", "minLength": 1, "maxLength": MAX_SCRIPT_LENGTH},
             "input_handles": arr(NAME, 2)}, ["input_handles"])
    kinds = [k for k, capability in REPAIR_CAPS.items() if capability in caps]
    if kinds:
        config = {k: NUMBER for k in ("alpha", "ridge", "mu", "tau", "seconds", "lr",
                                      "golden_weight", "quantile")}
        config.update({k: INTEGER for k in ("steps", "batch_size", "hidden", "rank", "seed")})
        config["second_layer"] = LAYER
        add("apply_repair_and_judge", "Build one staged candidate and evaluate its independent gate.",
            {"level": enum(*kinds), "layer_name": LAYER, "config": obj(config)}, ["level", "config"])
        add("checkpoint_op", "Commit a verified staged candidate, or discard it.",
            {"action": enum("commit", "rollback"), "reason": {"type": "string", "minLength": 1,
             "maxLength": 240}}, ["action", "reason"])
    return result


def validate(schema, value):
    kind = schema["type"]
    if kind == "object":
        if not isinstance(value, dict) or set(value) - set(schema["properties"]):
            raise ValueError("invalid tool argument object or unknown argument")
        if set(schema["required"]) - set(value):
            raise ValueError("missing required argument")
        for k, v in value.items():
            validate(schema["properties"][k], v)
    elif kind == "array":
        if not isinstance(value, list) or not schema["minItems"] <= len(value) <= schema["maxItems"]:
            raise ValueError("invalid argument array length")
        for item in value:
            validate(schema["items"], item)
    elif kind == "string":
        if not isinstance(value, str) or not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", 128):
            raise ValueError("invalid string argument")
        if "enum" in schema and value not in schema["enum"]:
            raise ValueError("unsupported tool argument choice")
    else:
        types = (int,) if kind == "integer" else (int, float)
        if isinstance(value, bool) or not isinstance(value, types) or not math.isfinite(value):
            raise ValueError("expected a finite numeric argument")
        if not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf):
            raise ValueError("numeric argument outside allowed range")
