"""Connect DeepSeek tool turns to the local, bounded surgery sandbox."""

import ast
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from secrets import randbelow
from tempfile import NamedTemporaryFile
from time import sleep
from zipfile import ZipFile

from .analysis import MAX_SCRIPT, _ARRAY_METHODS, _MAX_NODES, _NP_OPERATIONS, _OPERATIONS, _bare_handle_reads
from .deepseek import DeepSeekError


_MAX_PUBLIC_BYTES = 3000
_MAX_ARGUMENT_BYTES = 256 * 1024
_MAX_CALLS = 40
_MAX_OPEN_PROMPT_CALLS = 80
_MAX_PROVIDER_RETRIES = 3
_MAX_ROWS = 45 * 1024
_CHECKS = {"numeric_integrity", "validation_improved", "golden_safe", "compact_static"}
_HANDLE = {"type": "string", "pattern": r"^h[1-9][0-9]{0,3}$"}
_LAYER = {"type": "string", "minLength": 1, "maxLength": 128}
_ROW = {"type": "integer", "minimum": 0, "maximum": 2**53 - 1}
_NULL = {"type": "null"}
_BOOL = {"type": "boolean"}


def _object(properties, *required):
    return {"type": "object", "properties": properties, "required": list(required),
            "additionalProperties": False}


def _tool(name, description, parameters):
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": parameters}}


TOOLS = [
    _tool("forward_capture", "Capture local tensor handles and aggregate summaries. Start support collision "
          "analysis with layers:[] to keep the full cohort capture small. For support, truth holds raw "
          "counts, predictions already hold log estimates, and metadata contains mean_l1, num_joins, and structure. "
          "Select rows with a half-open {start,stop} range, a list, or a published integer index handle. To resolve "
          "up to 16 distinct support structure IDs into tables and filter columns, supply structure_ids as a list "
          "or a published one-dimensional handle, with row_indices:[] and layers:[]. For support first_token "
          "captures, an FFN output/input has shape [rows,1,width]; index [:,0,:]. For bottleneck replace, supply "
          "[rows,width] values in capture row order. For FFN add, [rows,width] offsets affect token zero, and "
          "row_indices may repeat support rows to batch two-sided finite-difference probes in one forward pass. "
          "Golden golden_gram:true requires one allowed linear layer (and optionally first_token:true) and returns "
          "golden_covariance, the weighted Gram matrix of layer inputs.",
          _object({
              "split": {"type": "string", "enum": ["support", "golden"]},
              "row_indices": {"anyOf": [{"type": "array", "items": _ROW, "maxItems": _MAX_ROWS},
                                        _object({"start": _ROW, "stop": _ROW}, "start", "stop"), _HANDLE]},
              "layers": {"type": "array", "items": _LAYER, "maxItems": 8, "uniqueItems": True},
              "structure_ids": {"anyOf": [{"type": "array", "items": _ROW, "minItems": 1, "maxItems": 16,
                                           "uniqueItems": True}, _HANDLE, _NULL]},
              "intervention": {"anyOf": [_object({
                  "layer": _LAYER, "operation": {"type": "string", "enum": ["add", "replace"]},
                  "values": _HANDLE,
              }, "layer", "operation", "values"), _NULL]},
              "golden_gram": _BOOL,
              "first_token": _BOOL,
          }, "split", "row_indices", "layers")),
    _tool("run_python", f"Run bounded numerical scripts, at most {_MAX_NODES} syntax nodes. "
          "Use assignments, indexing, arithmetic, bounded for loops (<=32 iterations via range or short tuples), "
          "and allowlisted np or torch calls. "
          "With handles {'x':'h1'}, x, STORE['x'] and STORE['h1'] read the declared array. Local assignments "
          "shadow bare aliases; exact STORE aliases take precedence. Print shapes or scalar aggregates over "
          "multiple elements. Use publish('name', array) "
          "for selected rows, group IDs, and other intermediate results. np.where(mask)[0] selects indices, "
          "and np.where(mask, a, b) selects values. "
          "Use np.soft_project(cov, rhs, lam) [cov:(d,d), rhs:(d,k) or (d,), scalar lam>0 -> lam*(cov+lam*I)^(-1)@rhs] "
          "and np.dual_kv_solve(cov, keys, values, lam, ridge_rel) [cov:(d_in,d_in), keys:(d_in,n), values:(r,n), "
          "scalar lam>0, scalar ridge_rel>0 -> returns right factor (r,d_in) minimizing ||right@keys - values||^2 "
          "in the soft nullspace of cov; pair with left:(d_out,r) so delta = left @ right]. "
          "Array methods: " + ", ".join(sorted(_ARRAY_METHODS)) + ". "
          "Use len for array length and bool, float, int, min, max or round for scalar values. "
          "Pass a literal list or tuple of arrays to "
          "np.concatenate and np.stack. "
          "Supported NumPy calls: " + ", ".join(sorted(_OPERATIONS | _NP_OPERATIONS)) + ".",
          _object({"code": {"type": "string", "minLength": 1, "maxLength": MAX_SCRIPT},
                   "handles": {"type": "object", "maxProperties": 32, "additionalProperties": _HANDLE,
                               "propertyNames": {"pattern": r"^[A-Za-z_][A-Za-z0-9_]{0,63}$"}}},
                  "code", "handles")),
    _tool("preview_hook", "Evaluate the bounded aggregate effect of a transient centered coordinate clamp.",
          _object({"layer": _LAYER, "center": _HANDLE, "direction": _HANDLE,
                   "limit": {"type": "number", "minimum": 0}}, "layer", "center", "direction", "limit")),
    _tool("apply_patch_and_judge", "Try a static low-rank weight update using local factor handles, either for "
          "a single layer ({layer,left,right}) or atomically across 1 to 4 allowed layers ({patches:[{layer,left,right}]}). "
          "Requires prior Go evidence from a successful support replacement and the sandbox's four judge gates.",
          {"anyOf": [
              _object({"layer": _LAYER, "left": _HANDLE, "right": _HANDLE}, "layer", "left", "right"),
              _object({"patches": {
                  "type": "array", "minItems": 1, "maxItems": 4,
                  "items": _object({"layer": _LAYER, "left": _HANDLE, "right": _HANDLE}, "layer", "left", "right"),
              }}, "patches"),
          ]}),
]
_PATCH_SCHEMA = {
    "anyOf": [
        _object({"layer": _LAYER, "left": _HANDLE, "right": _HANDLE}, "layer", "left", "right"),
        _object({"patches": {
            "type": "array", "minItems": 1, "maxItems": 4,
            "items": _object({"layer": _LAYER, "left": _HANDLE, "right": _HANDLE}, "layer", "left", "right"),
        }}, "patches"),
    ]
}
FAST_SCREEN_TOOL = _tool(
    "fast_screen_patch",
    "Run a low-cost (1-2 budget units) aggregate cluster validation and Golden drift screen on a candidate "
    "single- or multi-layer low-rank patch without consuming a formal judge attempt; always rolls back weights.",
    _PATCH_SCHEMA,
)
INSPECT_PATHOLOGY_TOOL = _tool(
    "inspect_subgraph_pathology",
    "Pure-forward white-box pathology probe strictly on the visible support split (1 budget unit). "
    "Groups support subqueries by (width, structure_id), reporting sample counts, signed mean log error, "
    "Q95/Q99, active-dimension collision index III, best pre-fusion linear editability (OOF recovery & SNR), "
    "and a post-fusion head folding ceiling probe. Returns diagnostic_verdict ('GO' or 'REJECT'). "
    "A 'GO' verdict authorizes surgical editing and apply_patch_and_judge.",
    _object({
        "min_width": {"type": "integer", "minimum": 1, "maximum": 10},
        "error_threshold": {"type": "number", "minimum": 0.1, "maximum": 10.0},
        "top_k": {"type": "integer", "minimum": 1, "maximum": 12},
    }),
)
SOLVE_WEIGHTED_TOOL = _tool(
    "solve_weighted_prefusion_stage",
    "Run deterministic zero-backprop float64 closed-form surgery strictly under torch.no_grad() (2 budget units) "
    "and publish compact (<500 KB) float32 low-rank factor handles into STORE ready for fast_screen_patch and "
    "apply_patch_and_judge; always rolls back weights. Supports two modes: "
    "'pre_fusion_cascade' (edits the adapter's default or selected linear layers sequentially) and "
    "'route_and_unfold' (3 layers [upstream, routing, unfold] to route "
    "high-error subqueries out of the Golden subspace and unfold non-monotonic fusion head ceilings). "
    "Parameter definitions and defaults (all optional): "
    "alpha_route (default -3.5): signed routing gain target_q = base_q + alpha_route*(true_log-base_log); "
    "negative values route under-estimated queries below the Golden output range into the 1024-D ReLU nullspace; "
    "lam_rel (default 8e-6, typical 2e-6..1e-4): relative Golden soft-nullspace scale for pre-fusion layers; "
    "mu_rel (default 0.18, typical 0.10..0.30): pre-fusion ridge strength; "
    "lam_unfold (default 1e-6, typical 5e-7..1e-5; avoid >1e-4 which breaks Golden nullspace protection): "
    "relative Golden soft-nullspace scale for unfold_layer; "
    "mu_unfold (default 0.05, typical 0.04..0.12): unfold ridge strength; "
    "width_weight_power (default 0.5), tail_weight_beta (default 0.5), enable_polish (default false; true can "
    "tighten w3/P99 further but may increase Golden drift unless polish_mu_rel >= 0.15 and unfold_golden_rms_cap is set), "
    "golden_extra_weights (default 3.0), rank (default 16).",
    _object({
        "mode": {"type": "string", "enum": ["route_and_unfold", "pre_fusion_cascade"]},
        "layers": {"anyOf": [{"type": "array", "items": _LAYER, "minItems": 1, "maxItems": 4, "uniqueItems": True}, _NULL]},
        "structure_ids": {"anyOf": [{"type": "array", "items": _ROW, "minItems": 1, "maxItems": 16, "uniqueItems": True}, _NULL]},
        "min_width": {"anyOf": [{"type": "integer", "minimum": 1, "maximum": 10}, _NULL]},
        "max_width": {"anyOf": [{"type": "integer", "minimum": 1, "maximum": 10}, _NULL]},
        "sign_filter": {"anyOf": [{"type": "string", "enum": ["over", "under"]}, _NULL]},
        "width_weight_power": {"type": "number", "minimum": 0.0, "maximum": 4.0},
        "tail_weight_beta": {"type": "number", "minimum": 0.0, "maximum": 5.0},
        "alpha_route": {"type": "number", "minimum": -8.0, "maximum": 8.0},
        "lam_rel": {"type": "number", "minimum": 1e-8, "maximum": 1.0},
        "mu_rel": {"type": "number", "minimum": 1e-4, "maximum": 5.0},
        "lam_unfold": {"type": "number", "minimum": 1e-8, "maximum": 1.0},
        "mu_unfold": {"type": "number", "minimum": 1e-4, "maximum": 5.0},
        "unfold_golden_rms_cap": {"anyOf": [{"type": "number", "minimum": 0.005, "maximum": 1.0}, _NULL]},
        "enable_polish": _BOOL,
        "polish_mu_rel": {"type": "number", "minimum": 1e-4, "maximum": 5.0},
        "rank": {"type": "integer", "minimum": 1, "maximum": 32},
        "golden_extra_weights": {"type": "number", "minimum": 0.5, "maximum": 20.0},
    }),
)
TOOLS_WITH_FAST_SCREEN = [*TOOLS, FAST_SCREEN_TOOL]
TOOLS_NEURO_SYMBOLIC = [*TOOLS, FAST_SCREEN_TOOL, INSPECT_PATHOLOGY_TOOL, SOLVE_WEIGHTED_TOOL]
_PARAMETERS = {tool["function"]["name"]: tool["function"]["parameters"] for tool in TOOLS_NEURO_SYMBOLIC}
_TYPES = {"array": list, "boolean": bool, "integer": int, "null": type(None), "object": dict, "string": str}
_CALL_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_GO = re.compile(r"GO\s+(\S+)\s+(\S+)\s+(\S+)")
_ANALYSIS_HINTS = {
    "unsupported_operation": "Use only the numeric operations listed in the tool description. "
                             "Use publish to retain intermediate arrays.",
    "unsupported_syntax": "Use assignments, indexing and numerical expressions. Use np.where for conditional selection.",
    "node_limit": "Split the calculation across short scripts and publish intermediate handles.",
    "print_disclosure": "Print shapes or scalar aggregates over multiple elements. Publish selected values and indices.",
    "unbound_name": "Declare the input handles for this call. Assign other variables in this script or publish "
                    "them as handles from the earlier script.",
    "execution_rejected": "Check shapes, index bounds, finiteness and work limits. Print shapes to debug.",
}


def _json(value):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return text, len(text.encode("utf-8"))


def _valid(value, schema):
    if "anyOf" in schema:
        return any(_valid(value, option) for option in schema["anyOf"])
    kind = schema.get("type")
    if kind == "number":
        if type(value) not in (int, float) or not math.isfinite(value):
            return False
    elif kind and type(value) is not _TYPES[kind]:
        return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if kind in ("number", "integer"):
        return schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf)
    if kind == "object":
        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties", False)
        if len(value) > schema.get("maxProperties", math.inf) or not set(schema.get("required", ())) <= value.keys():
            return False
        for key, item in value.items():
            child = properties.get(key, additional)
            if child is False or not _valid(key, schema.get("propertyNames", {})) or not _valid(item, child):
                return False
        return True
    if kind == "array":
        return (schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", math.inf)
                and all(_valid(item, schema["items"]) for item in value)
                and (not schema.get("uniqueItems") or len(set(value)) == len(value)))
    if type(value) is str:
        return (schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", math.inf)
                and ("pattern" not in schema or re.fullmatch(schema["pattern"], value) is not None))
    return True


def _unique_pairs(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate JSON field")
    return value


def _arguments(name, raw):
    if name not in _PARAMETERS:
        return None
    try:
        if len(raw.encode("utf-8")) > _MAX_ARGUMENT_BYTES:
            return None
        value = json.loads(raw, object_pairs_hook=_unique_pairs)
        # This also rules out nonfinite numbers and isolated JSON surrogate escapes.
        if _valid(value, _PARAMETERS[name]) and _json(value)[1] <= _MAX_ARGUMENT_BYTES:
            return value
    except (ValueError, OverflowError, RecursionError):
        pass
    return None


def _request(client, messages, *, tools_enabled=True, tool_schema=None):
    active_tools = TOOLS if tool_schema is None else tool_schema
    try:
        message = client.complete(list(messages), active_tools if tools_enabled else [])
    except DeepSeekError as error:
        http_status, error_code, phase = error.http_status, error.code, error.phase
    except Exception:
        http_status, error_code, phase = None, "unexpected_client_error", None
    else:
        if (type(message) is not dict or message.get("role") != "assistant"
                or (message.get("content") is not None and type(message["content"]) is not str)):
            raise DeepSeekError("DeepSeek returned an invalid assistant message", code="invalid_response")
        calls = message.get("tool_calls")
        if calls is None:
            calls = []
        if calls and not tools_enabled:
            raise DeepSeekError("DeepSeek returned a tool call on the final answer turn", code="tools_disabled")
        if (type(calls) is not list or (calls and type(message.get("reasoning_content")) is not str)):
            raise DeepSeekError("DeepSeek returned an invalid tool turn", code="invalid_tool_turn")
        seen_ids = set()
        replay_calls = []
        for call in calls:
            if type(call) is not dict or type(call.get("function")) is not dict:
                raise DeepSeekError("DeepSeek returned an invalid tool call", code="invalid_tool_turn")
            call_id, function = call.get("id"), call["function"]
            if (type(call_id) is not str or not _CALL_ID.fullmatch(call_id) or call_id in seen_ids
                    or call.get("type") != "function"
                    or type(function.get("name")) is not str or type(function.get("arguments")) is not str):
                raise DeepSeekError("DeepSeek returned an invalid tool call", code="invalid_tool_turn")
            seen_ids.add(call_id)
            replay_calls.append({"id": call_id, "type": "function", "function": {
                "name": function["name"], "arguments": function["arguments"],
            }})
        replay = {"role": "assistant", "content": message.get("content")}
        if replay_calls:
            replay.update(tool_calls=replay_calls, reasoning_content=message["reasoning_content"])
        return replay, replay_calls
    raise DeepSeekError("DeepSeek completion failed", http_status=http_status, code=error_code, phase=phase)


def _request_with_retry(client, messages, retries, *, allow_retry=True, tools_enabled=True, tool_schema=None):
    try:
        return _request(client, messages, tools_enabled=tools_enabled, tool_schema=tool_schema)
    except DeepSeekError as error:
        if not allow_retry or not error.retryable or len(retries) >= _MAX_PROVIDER_RETRIES:
            raise
        retries.append(error.code or "http_error")
    sleep(2 ** (len(retries) - 1))
    return _request(client, messages, tools_enabled=tools_enabled, tool_schema=tool_schema)


def _tool_message(call, content):
    return {"role": "tool", "tool_call_id": call["id"], "content": content}


def check_deepseek(client):
    """Verify an end-to-end tool turn using a synthetic scalar challenge."""
    code = 'print(np.mean(STORE["probe"]))'
    messages = [
        {"role": "system", "content": "Call run_python once with code `" + code + "` and bindings "
         '`{"probe":"h1"}`. After the receipt, reply with only the number in its output.'},
        {"role": "user", "content": "Run the synthetic tool protocol check."},
    ]
    retries = []
    message, calls = _request_with_retry(client, messages, retries)
    if len(calls) != 1:
        raise DeepSeekError("DeepSeek did not issue the verification tool call")
    call = calls[0]
    name, raw = call["function"]["name"], call["function"]["arguments"]
    arguments = _arguments(name, raw)
    if name != "run_python" or arguments is None or arguments["handles"] != {"probe": "h1"}:
        raise DeepSeekError("DeepSeek returned invalid verification tool arguments")
    try:
        verified_code = ast.dump(ast.parse(arguments["code"])) == ast.dump(ast.parse(code))
    except (ValueError, SyntaxError, RecursionError):
        verified_code = False
    if not verified_code:
        raise DeepSeekError("DeepSeek returned invalid verification tool arguments")

    # Serve the known mean of two identical synthetic values for precisely the checked script.
    challenge = str(randbelow(9_000_000_000) + 1_000_000_000)
    receipt = {"status": "ok", "output": challenge + ".0\n", "handles": {}}
    messages.extend((message, _tool_message(call, _json(receipt)[0])))
    message, calls = _request_with_retry(client, messages, retries)
    if calls or not re.fullmatch(challenge + r"(?:\.0+)?", (message.get("content") or "").strip()):
        raise DeepSeekError("DeepSeek did not acknowledge the verification tool receipt")
    result = {"status": "verified", "model": client.model, "tool": "run_python", "rounds": 2}
    if retries:
        result["provider_retries"] = retries
    return result


def _go_evidence(arguments, receipt, replaced_predictions):
    output = receipt.get("output")
    if not replaced_predictions or type(output) is not str:
        return False
    for line in output.splitlines():
        marker = _GO.fullmatch(line.strip())
        if marker is None:
            continue
        try:
            collision, energy, restoration = map(float, marker.groups())
        except ValueError:
            continue
        if 0 <= collision <= .25 and .45 <= energy <= 1 and .30 <= restoration <= 1:
            break
    else:
        return False
    try:
        tree = ast.parse(arguments["code"])
    except (SyntaxError, ValueError, RecursionError):
        return False
    bindings = arguments["handles"]
    if any(bindings[name] in replaced_predictions for name in _bare_handle_reads(tree, bindings)):
        return True
    bound = {handle: handle for handle in bindings.values()} | bindings
    # A successful straight-line script evaluates every literal STORE subscript.
    return any(isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "STORE"
               and isinstance(node.slice, ast.Constant) and type(node.slice.value) is str
               and bound.get(node.slice.value) in replaced_predictions for node in ast.walk(tree))


def _error_receipt(sandbox, code, *, status="error"):
    return {"status": status, "code": code, "budget": sandbox.budget}


def _unbound_store_keys(arguments):
    try:
        tree = ast.parse(arguments["code"])
    except (SyntaxError, ValueError, RecursionError):
        return []
    bindings = arguments["handles"]
    bound_keys = bindings.keys() | set(bindings.values())
    return sorted({node.slice.value for node in ast.walk(tree) if isinstance(node, ast.Subscript)
                   and isinstance(node.value, ast.Name) and node.value.id == "STORE"
                   and isinstance(node.slice, ast.Constant) and type(node.slice.value) is str
                   and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", node.slice.value)
                   and node.slice.value not in bound_keys})[:8]


def _dispatch(sandbox, name, arguments, go):
    if name not in _PARAMETERS:
        return _error_receipt(sandbox, "unknown_tool")
    if arguments is None:
        return _error_receipt(sandbox, "invalid_request")
    if name == "apply_patch_and_judge" and not go:
        return _error_receipt(sandbox, "go_evidence_required", status="rejected")
    if name == "run_python":
        missing = _unbound_store_keys(arguments)
        if missing:
            return {**_error_receipt(sandbox, "unbound_store_alias"), "missing_aliases": missing,
                    "declared_aliases": sorted(arguments["handles"]),
                    "hint": "Use STORE['x'] or STORE['h1'] with handles {'x':'h1'}. Declare every handle you read."}
    return getattr(sandbox, name)(**arguments)


def _bounded_receipt(sandbox, result):
    try:
        if type(result) is dict:
            content, size = _json(result)
            if size <= _MAX_PUBLIC_BYTES:
                return result, content
    except (ValueError, TypeError, RecursionError):
        pass
    error = _error_receipt(sandbox, "invalid_tool_receipt")
    return error, _json(error)[0]


def _approved_patch(sandbox, result):
    payload = sandbox.committed_patch_bytes
    checks = result.get("checks")
    if (type(payload) is not bytes or not 0 < len(payload) < 500_000
            or type(result.get("patch_bytes")) is not int or result["patch_bytes"] != len(payload)
            or type(checks) is not dict or set(checks) != _CHECKS or not all(v is True for v in checks.values())):
        raise RuntimeError("invalid committed patch receipt")
    return payload


def _trace(stream, event, **data):
    stream.write(_json({"event": event, **data})[0] + "\n")
    stream.flush()


def _save_incumbent(directory, incumbent, receipt, call, provider_round):
    payload = incumbent["payload"]
    if (not 0 < len(payload) < 500_000 or receipt["patch_sha256"] != sha256(payload).hexdigest()
            or receipt["patch_bytes"] != len(payload) or receipt["attempt"] != incumbent["attempt"]):
        raise RuntimeError("inconsistent incumbent receipt")
    evidence = {"call": call, "provider_round": provider_round, "result": receipt, "factors": incumbent["factors"]}
    path = directory / f"attempt-{incumbent['attempt']}.zip"
    with NamedTemporaryFile(dir=directory, prefix=".attempt-") as staged:
        with ZipFile(staged, "w") as archive:
            archive.writestr("patch.pt", payload)
            archive.writestr("receipt.json", _json(evidence)[0])
        staged.flush()
        os.fsync(staged.fileno())
        os.link(staged.name, path)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


_COLLISION_GROUPS = ("over_est_join3orless", "over_est_join4plus", "under_est_join3orless", "under_est_join4plus")
_COLLISION_ALIASES = ("truth", "pred", "dist", "joins", "structure")


def _conflicting_groups(output, support_rows):
    """Read the four aggregate lines of the trusted balanced collision calculator."""
    groups = {}
    if not isinstance(output, str):
        return []
    for line in output.splitlines():
        parts = line.split()
        if len(parts) != 3 or parts[0] not in _COLLISION_GROUPS or parts[0] in groups:
            return []
        try:
            n, iii = float(parts[1]), float(parts[2])
        except ValueError:
            return []
        if (not n.is_integer() or not 0 <= n <= support_rows or not 0 <= iii <= 1
                or (n > 0 and iii <= .25) or (n == 0 and iii != 0)):
            return []
        groups[parts[0]] = int(n)
    if set(groups) != set(_COLLISION_GROUPS) or sum(groups.values()) > support_rows:
        return []
    return [key for key, count in groups.items() if count]


def _refusal_instruction(groups):
    return (
        "Give your final diagnosis now, as exactly one bare JSON object in assistant content. "
        "Choose cluster_id as an exact signed join-depth name from these observed nonempty groups: "
        + ", ".join(groups) + ". A numerical structure identifier is never a cluster_id. "
        "Use the calculator's measured collision_index_III for your selected group. Build "
        "top_conflicting_subgraphs as a JSON array of objects containing the tables and filter_columns "
        "from the successful structures lookup. Write your own specific actionable recommendation. "
        'The required shape is {"cluster_id":"<group name>","decision":"REJECT",'
        '"reason_code":"INPUT_FEATURE_BLINDSPOT","evidence":{"collision_index_III":<measured number>,'
        '"top_conflicting_subgraphs":[{"tables":[...],"filter_columns":[...]}]},'
        '"actionable_recommendation":"<your recommendation>"}.'
    )


def _run(sandbox, client, stream, mission, inventory, max_calls, program_resolver=None):
    fwd_cost_init = inventory.get("forward_cost") or {}
    if "inspect_subgraph_pathology" in fwd_cost_init:
        sys_prompt = (
            "Use only the local sandbox tools provided in your tool definitions. "
            "Start diagnosis by calling inspect_subgraph_pathology on the visible support split. "
            "If diagnostic_verdict is 'REJECT', do NOT modify any weights and return exactly one JSON object "
            "beginning with { and ending with }. "
            "If diagnostic_verdict is 'GO', surgical editing is authorized: use solve_weighted_prefusion_stage "
            "(and optionally forward_capture/run_python for deeper white-box checks) to design compact (<500 KB) "
            "low-rank patches strictly under zero backpropagation, screen them via fast_screen_patch, and submit "
            "via apply_patch_and_judge."
        )
    else:
        sys_prompt = (
            "Use only the four local tools for the task. Tool data stays behind handles. "
            "Use straight-line vectorized analysis with prebound np and torch. Limit each script to assignments, "
            "indexing, allowlisted numeric calls, print and publish. For example, with handles {'sample':'h1'}, "
            "code can be `print(sample.shape, np.mean(sample))`. Declare inputs on every call. Publish intermediate "
            "arrays for later steps. Start support diagnosis by capturing all support rows with layers:[]. "
            "When stopping with a refusal, put exactly one JSON object in the assistant message content. "
            "Begin the content with { and end it with }. "
            "Before proposing a merge, record Go evidence from a successful support replacement. Read its prediction "
            "handle and use print('GO', III, E5, restore) in the same run_python "
            "call to report III <= 0.25, E5 >= 0.45, and restoration >= 0.30 as fractions."
        )
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": mission + "\n\nLocal sandbox inventory: " + _json(inventory)[0]},
    ]
    count = rounds = 0
    retries = []
    dual = inventory.get("max_judge_attempts") == 2
    step_limit = getattr(sandbox, "refusal_step_limit", None)
    capture_bindings = set()
    conflict_groups = []
    collision_call = None
    refusal_turn = None
    judge_rounds = []
    directory = Path(stream.name).parent
    if dual:
        has_fast_screen = "fast_screen_patch" in (inventory.get("forward_cost") or {})
        feedback_clause = (
            "Formal PG plan and validation judgment is available through apply_patch_and_judge, "
            "and cheap aggregate Q-error screening is available through fast_screen_patch."
            if has_fast_screen
            else "In this mode validation feedback is available only through apply_patch_and_judge."
        )
        if "inspect_subgraph_pathology" in fwd_cost_init:
            replace_clause = (
                "An eligible incumbent is saved locally. The revision replaces it if it strictly improves "
                "root P-error P99, root P-error P95, or root_total_cost_change_pct without regressing any of them "
                "(or strictly improves subquery_q_p99/root_p_p99), with zero Golden regressions and all gates satisfied."
            )
        else:
            replace_clause = (
                "An eligible incumbent is saved locally. The revision replaces it only if neither validation "
                "subquery Q-error P99 nor root P-error P99 increases and at least one decreases, "
                "with zero Golden regressions and all existing gates satisfied."
            )
        messages[0]["content"] += (
            " You have up to two judged complete patch proposals. Submit the first proposal as the last call "
            "of its turn. Both are evaluated on clean weights. " + feedback_clause + " After reading the first aggregate score, "
            "you can stop or submit a full revision in a later turn. All previous handles remain available. "
            + replace_clause
        )

    def finish(reason, final_text="", **details):
        result = {"status": reason, "calls": count, "rounds": rounds, "final_text": final_text, **details}
        if refusal_turn is not None:
            result["refusal_final_turn"] = {**refusal_turn, "provider_answered": bool(final_text)}
        payload = None
        if dual:
            result.update(judge_attempts=len(judge_rounds), judge_rounds=list(judge_rounds),
                          selected_attempt=None, stop_reason=reason)
            incumbent = sandbox.incumbent
            if incumbent is not None:
                payload = sandbox.finalize_selection()
                result.update(status="committed", final_text="", selected_attempt=incumbent["attempt"],
                              patch_bytes=len(payload), patch_sha256=incumbent["patch_sha256"],
                              score=incumbent["score"])
        return result, payload, retries

    replaced_predictions = set()
    go = False
    while count < max_calls or refusal_turn is not None:
        if step_limit and (rounds + len(retries) >= step_limit or count >= step_limit):
            return finish("refusal_step_limit")
        rounds += 1
        if refusal_turn is not None:
            refusal_turn["provider_round"] = rounds
        try:
            fwd_cost = inventory.get("forward_cost") or {}
            if "inspect_subgraph_pathology" in fwd_cost:
                active_schema = [
                    tool for tool in TOOLS_NEURO_SYMBOLIC
                    if tool["function"]["name"] != "fast_screen_patch" or "fast_screen_patch" in fwd_cost
                ]
            elif "fast_screen_patch" in fwd_cost:
                active_schema = TOOLS_WITH_FAST_SCREEN
            else:
                active_schema = TOOLS
            message, calls = _request_with_retry(client, messages, retries,
                                                  tools_enabled=refusal_turn is None,
                                                  allow_retry=not step_limit or rounds + len(retries) < step_limit,
                                                  tool_schema=active_schema)
        except DeepSeekError as error:
            detail = {"http_status": error.http_status} if type(error.http_status) is int else {}
            if error.code is not None:
                detail["provider_error_code"] = error.code
            if error.phase is not None:
                detail["provider_error_phase"] = error.phase
            return finish("provider_error", **detail)
        if not calls:
            content = (message.get("content") or "").encode("utf-8", errors="replace")
            final = content[:_MAX_PUBLIC_BYTES].decode("utf-8", errors="ignore")
            return finish("model_stopped", final)
        messages.append(message)
        for index, call in enumerate(calls[:max_calls - count]):
            if step_limit and count + 1 >= step_limit:
                return finish("refusal_step_limit")
            count += 1
            name, raw = call["function"]["name"], call["function"]["arguments"]
            arguments = _arguments(name, raw)
            reference = None
            invalid_reference = False
            if (program_resolver is not None and name == "run_python" and arguments is not None
                    and arguments["code"].startswith("@")):
                reference = arguments["code"]
                try:
                    script = program_resolver(reference)
                    if not isinstance(script, str) or not 0 < len(script) <= MAX_SCRIPT:
                        raise ValueError("invalid numerical program")
                    arguments = {**arguments, "code": script}
                except ValueError:
                    invalid_reference = True
            if judge_rounds and judge_rounds[-1] == rounds:
                raw_result = _error_receipt(sandbox, "next_provider_round_required")
            elif invalid_reference:
                raw_result = _error_receipt(sandbox, "invalid_program_reference")
            else:
                raw_result = _dispatch(sandbox, name, arguments, go)
            if name == "run_python" and isinstance(raw_result, dict) and raw_result.get("code") == "analysis_rejected":
                fallback = "Use straight-line expressions, print aggregates, and publish arrays as handles."
                raw_result = {**raw_result, "hint": _ANALYSIS_HINTS.get(raw_result.get("analysis_reason"), fallback)}
            if isinstance(raw_result, dict) and "fast_screen_patch" in (inventory.get("forward_cost") or {}):
                raw_result = {**raw_result, "calls_remaining": max_calls - count}
            result, content = _bounded_receipt(sandbox, raw_result)
            _trace(stream, "tool", call=count, name=name if name in _PARAMETERS else "unknown", arguments=arguments,
                   result=result, **({"provider_round": rounds} if dual else {}),
                   **({"provider_code": reference} if reference is not None else {}))
            if dual and name == "apply_patch_and_judge" and "attempt" in result:
                if result["attempt"] != len(judge_rounds) + 1:
                    raise RuntimeError("inconsistent judge attempt")
                judge_rounds.append(rounds)
                if result["status"] == "incumbent":
                    _save_incumbent(directory, sandbox.incumbent, result, count, rounds)
                    os.fsync(stream.fileno())
                if len(judge_rounds) == 2:
                    return finish("judge_limit")
                if not result.get("score"):
                    return finish("judge_unverified")
            if name == "apply_patch_and_judge" and result.get("status") == "committed":
                payload = _approved_patch(sandbox, result)
                return {"status": "committed", "calls": count, "rounds": rounds, "final_text": "",
                        "patch_bytes": len(payload), "patch_sha256": sha256(payload).hexdigest()}, payload, retries
            if sandbox.committed_patch_bytes is not None:
                raise RuntimeError("sandbox committed without a valid tool receipt")
            if result.get("status") == "ok" and arguments is not None:
                intervention = arguments.get("intervention")
                if (name == "forward_capture" and arguments["split"] == "support" and intervention is not None
                        and intervention["operation"] in ("replace", "add")
                        and _valid(result.get("predictions"), _HANDLE)):
                    replaced_predictions.add(result["predictions"])
                if name == "run_python" and not go:
                    go = _go_evidence(arguments, result, replaced_predictions)
                if name == "inspect_subgraph_pathology" and not go and result.get("diagnostic_verdict") == "GO":
                    go = True
            messages.append(_tool_message(call, content))
            if program_resolver is None or result.get("status") != "ok" or arguments is None:
                continue
            if name == "forward_capture" and arguments.get("split") == "support":
                if (arguments.get("intervention") is None and result.get("rows") == inventory["rows"]["support"]
                        and "metadata" in result):
                    meta = result["metadata"]
                    handles = (result.get("truth"), result.get("predictions"), meta.get("mean_l1"),
                               meta.get("num_joins"), meta.get("structure"))
                    if all(_valid(handle, _HANDLE) for handle in handles):
                        capture_bindings.add(handles)
                structures = result.get("structures")
                if arguments.get("structure_ids") and conflict_groups and isinstance(structures, dict) and structures:
                    refusal_turn = {"tools_enabled": False, "collision_call": collision_call, "structure_call": count,
                                    "candidate_groups": conflict_groups, "skipped_batch_calls": len(calls) - index - 1}
                    step_limit = min(step_limit or 8, 8)
                    # Replay the executed prefix with one receipt for each call ID.
                    message["tool_calls"] = calls[:index + 1]
                    messages.append({"role": "user", "content": _refusal_instruction(conflict_groups)})
                    break
            elif reference == "@balanced/collision":
                bound = tuple(arguments["handles"].get(alias) for alias in _COLLISION_ALIASES)
                conflict_groups = (_conflicting_groups(result.get("output"), inventory["rows"]["support"])
                                   if bound in capture_bindings else [])
                collision_call = count if conflict_groups else None
    return finish("tool_limit")


def run_deepseek(sandbox, client, *, trace_path, mission, max_calls=30, patch_path=None, program_resolver=None):
    """Run a fresh sandbox session, recording bounded local receipts and any approved patch."""
    inventory = sandbox.describe()
    fwd_cost = inventory.get("forward_cost") or {}
    call_cap = (
        _MAX_OPEN_PROMPT_CALLS
        if ("fast_screen_patch" in fwd_cost or "solve_weighted_prefusion_stage" in fwd_cost)
        else _MAX_CALLS
    )
    if type(max_calls) is not int or not 1 <= max_calls <= call_cap:
        raise ValueError(f"tool call limit must be an integer from 1 to {call_cap}")
    if type(mission) is not str or not mission.strip():
        raise ValueError("a nonempty surgery mission is required")
    if sandbox.committed_patch_bytes is not None:
        raise ValueError("a fresh surgery sandbox is required")
    trace_path = Path(trace_path)
    patch_path = trace_path.with_name("candidate-patch.pt") if patch_path is None else Path(patch_path)
    if trace_path.resolve() == patch_path.resolve():
        raise ValueError("trace and patch paths must be distinct")
    if os.path.lexists(patch_path):
        raise FileExistsError("the requested patch output already exists")
    dual = inventory.get("max_judge_attempts") == 2
    if dual and any(os.path.lexists(trace_path.parent / f"attempt-{i}.zip") for i in (1, 2)):
        raise FileExistsError("the requested attempt archive already exists")
    stream = open(trace_path, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o600))
    written_patch = False
    staged = None
    try:
        with stream:
            _trace(stream, "start", model=client.model, max_calls=max_calls, inventory=inventory)
            result, payload, retries = _run(sandbox, client, stream, mission, inventory, max_calls, program_resolver)
            if retries:
                result["provider_retries"] = retries
            if payload is not None:
                with NamedTemporaryFile(dir=patch_path.parent, prefix=".patch-", delete=False) as pending:
                    staged = Path(pending.name)
                    pending.write(payload)
                    pending.flush()
                    os.fsync(pending.fileno())
                os.link(staged, patch_path)
                written_patch = True
                staged.unlink()
                staged = None
            result["budget"] = sandbox.budget
            _trace(stream, "finish", **result)
            os.fsync(stream.fileno())
    except BaseException:
        try:
            if (dual or sandbox.committed_patch_bytes is not None) and not sandbox.rollback():
                raise RuntimeError("could not roll back the sandbox after a session failure") from None
        finally:
            if written_patch:
                patch_path.unlink(missing_ok=True)
            if staged is not None:
                staged.unlink(missing_ok=True)
            if not dual or not any((trace_path.parent / f"attempt-{i}.zip").exists() for i in (1, 2)):
                trace_path.unlink(missing_ok=True)
        raise
    return result
