"""Recognize the direct PostgreSQL partial/Gather/finalize aggregation path."""

FINALIZE_REPLAY_PATCH = "parallel_finalize_replay.patch"
FINALIZE_REPLAY_PIN = "parallel_finalize_replay_patch_sha256"
FINALIZE_REPLAY_SETTING = "cardest_doctor.replay_finalize_workers"
FINALIZE_KEEP_TOP_HASH_SETTING = "cardest_doctor.replay_finalize_keep_top_hash"
FINALIZE_REPLAY_WITNESS = "parallel_finalize_replay"
FINALIZE_WORKER_CAP_WITNESS = "parallel_finalize_worker_cap"
FINALIZE_TOP_HASH_WITNESS = "parallel_finalize_top_hash"
MERGE_MATERIAL_WITNESS = "merge_material_inner_replay"


def finalize_workers(plan):
    if (plan.get("Node Type"), plan.get("Strategy"), plan.get("Partial Mode")) != (
        "Aggregate", "Plain", "Finalize"
    ):
        return None
    children = plan.get("Plans", ())
    if len(children) != 1:
        return None
    gather = children[0]
    workers = gather.get("Workers Planned")
    if gather.get("Node Type") != "Gather" or type(workers) is not int or workers < 1 or gather.get("Single Copy") is True:
        return None
    partials = gather.get("Plans", ())
    if len(partials) == 1:
        partial = partials[0]
        if (partial.get("Node Type"), partial.get("Strategy"), partial.get("Partial Mode")) == (
            "Aggregate", "Plain", "Partial"
        ):
            return workers
    return None


def finalize_has_top_hash(plan):
    if finalize_workers(plan) is None:
        return False
    input_paths = plan['Plans'][0]['Plans'][0].get('Plans', ())
    return len(input_paths) == 1 and input_paths[0].get('Node Type') == 'Hash Join'
