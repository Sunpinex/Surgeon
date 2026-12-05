"""Recognize a base Gather below a Nested Loop and serial Hash Join ancestors."""

import re


OUTER_GATHER_REPLAY_PATCH = "nested_outer_gather_replay.patch"
OUTER_GATHER_REPLAY_PIN = "nested_outer_gather_replay_patch_sha256"
OUTER_GATHER_REPLAY_SETTING = "cardest_doctor.replay_nested_outer_gather"
OUTER_GATHER_REPLAY_WITNESS = "nested_outer_gather_replay"


def outer_gather_replay_selector(plan):
    if (plan.get("Node Type"), plan.get("Strategy"), plan.get("Partial Mode")) != (
        "Aggregate", "Plain", "Simple"
    ):
        return None
    inputs = plan.get("Plans", ())
    if len(inputs) != 1 or inputs[0].get("Parent Relationship", "Outer") != "Outer":
        return None
    join = inputs[0]
    # The native V7 replay acts on a base-relation path. Serial Inner Hash
    # Joins may therefore wrap this Nested Loop without changing its witness.
    # Follow only their Outer branch; unrelated joins remain out of scope.
    while join.get("Node Type") == "Hash Join":
        children = join.get("Plans", ())
        if (join.get("Join Type") != "Inner" or join.get("Parallel Aware") is True
                or len(children) != 2 or children[0].get("Parent Relationship") != "Outer"
                or children[1].get("Parent Relationship") != "Inner"):
            return None
        join = children[0]
    if (join.get("Node Type"), join.get("Join Type")) != ("Nested Loop", "Inner"):
        return None
    children = join.get("Plans", ())
    if (len(children) != 2 or children[0].get("Parent Relationship") != "Outer"
            or children[1].get("Parent Relationship") != "Inner"):
        return None
    gather = children[0]
    workers = gather.get("Workers Planned")
    if (gather.get("Node Type") != "Gather" or gather.get("Single Copy") is True
            or type(workers) is not int or not 0 < workers <= 1024):
        return None
    nodes = gather.get("Plans", ())
    if len(nodes) != 1:
        return None
    scan = nodes[0]
    alias = scan.get("Alias")
    if (scan.get("Node Type") != "Seq Scan" or scan.get("Parallel Aware") is not True or scan.get("Plans")
            or scan.get("Parent Relationship", "Outer") != "Outer"
            or not isinstance(alias, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]{0,62}", alias)):
        return None
    pending = [plan]
    aliases = set()
    while pending:
        node = pending.pop()
        if node is not scan and node.get("Parallel Aware") is True:
            return None
        if node is not gather and node.get("Node Type") in ("Gather", "Gather Merge"):
            return None
        node_alias = node.get("Alias")
        if isinstance(node_alias, str):
            if node_alias in aliases:
                return None
            aliases.add(node_alias)
        pending.extend(node.get("Plans", ()))
    return f"{alias}:{workers}"
