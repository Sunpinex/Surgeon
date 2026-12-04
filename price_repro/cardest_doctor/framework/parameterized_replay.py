"""Select native parameterized index replay targets from a verbose PG plan."""
from __future__ import annotations

from collections import Counter
import re

from price.sql import _LEXER


INDEX_REPLAY_PATCH = "parameterized_index_replay.patch"
INDEX_REPLAY_PIN = "parameterized_index_replay_patch_sha256"
INDEX_REPLAY_SETTING = "cardest_doctor.replay_index_outer"
INDEX_REPLAY_WITNESS = "parameterized_index_replay"

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*\Z")
_INDEX_SCAN = {"Index Scan", "Index Only Scan"}
_QUAL_FIELDS = ("Index Cond", "Filter", "Order By")


def _aliases(plan):
    alias = plan.get("Alias")
    aliases = Counter((alias,)) if isinstance(alias, str) else Counter()
    for child in plan.get("Plans", ()):
        aliases.update(_aliases(child))
    return aliases


def _qualifiers(expression):
    tokens = [(m.lastgroup, m[0]) for m in _LEXER.finditer(expression) if m.lastgroup != "skip"]
    return {left[1].strip('"') for left, dot, right in zip(tokens, tokens[1:], tokens[2:])
            if left[0] in {"word", "quoted"} and dot == ("symbol", ".")
            and right[0] in {"word", "quoted"}}


def index_replay_targets(plan):
    """Find unambiguous outer aliases referenced by direct NestLoop inner indexes.

    The native filter is a path-selection hint. The caller must still require
    exact equality of complete physical plans after the true-cardinality recost.
    """
    aliases = _aliases(plan)
    targets = {}

    def walk(node, available, direct_index_inner=False):
        children = node.get("Plans", ())
        if direct_index_inner and node.get("Node Type") in _INDEX_SCAN:
            alias, index = node.get("Alias"), node.get("Index Name")
            if (aliases[alias] == 1 and isinstance(index, str) and _IDENTIFIER.fullmatch(alias)
                    and _IDENTIFIER.fullmatch(index) and isinstance(node.get("Index Cond"), str)):
                qualifiers = set()
                for field in _QUAL_FIELDS:
                    expression = node.get(field, ())
                    for part in (expression,) if isinstance(expression, str) else expression:
                        qualifiers.update(_qualifiers(part))
                outer = (qualifiers & aliases.keys()) - {alias}
                if outer and outer <= available and all(aliases[name] == 1 and _IDENTIFIER.fullmatch(name) for name in outer):
                    targets[alias] = f"{alias}:{index}={','.join(sorted(outer))}"
        if (node.get("Node Type") == "Nested Loop" and len(children) == 2
                and children[0].get("Parent Relationship") == "Outer"
                and children[1].get("Parent Relationship") == "Inner"):
            walk(children[0], available)
            walk(children[1], available | _aliases(children[0]).keys(), direct_index_inner=True)
        else:
            for child in children:
                walk(child, available)

    walk(plan, set())
    return targets


def changed_index_replay_setting(target, observed):
    """Keep a selected outer relation set only when that native choice changed."""
    selected = index_replay_targets(target)
    current = index_replay_targets(observed)
    changed = [entry for alias, entry in selected.items() if current.get(alias) != entry]
    return ";".join(sorted(changed))


def valid_index_replay_witness(marker, plan):
    if not isinstance(marker, str) or not marker:
        return False
    selectors = marker.split(";")
    targets = set(index_replay_targets(plan).values())
    return selectors == sorted(set(selectors)) and set(selectors) <= targets
