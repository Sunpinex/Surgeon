"""Unit tests for Track-B zero-backprop blindspot residual sketch."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from price.sql import parse_sql
from wsp_card.core.blindspot_sketch import (
    SketchFitConfig,
    apply_blindspot_sketch_cards,
    fit_blindspot_sketch,
    load_blindspot_sketch,
    predict_sketch_log_deltas,
    save_blindspot_sketch,
)
from wsp_card.core.subquery_data import filter_columns_signature, join_subgraph_signature


def _make_correlated_2d_queries(n: int, *, seed: int):
    """Build correlated 2-column queries where 1-D marginals collide but 2-D (x, y) determines truth."""
    rng = np.random.default_rng(seed)
    queries = []
    base_logs = []
    true_logs = []
    sources = []
    for i in range(n):
        x = float(rng.uniform(0.0, 100.0))
        y = float(rng.uniform(0.0, 100.0))
        sql = f"SELECT COUNT(*) FROM t1, t2 WHERE t1.id = t2.t1_id AND t1.x >= {x:.2f} AND t2.y <= {y:.2f}"
        q = parse_sql(sql)
        # Base 1-D model assumes independence -> predicts constant ~ 6.0 regardless of (x, y) corner
        base_lp = 6.0
        # True cardinality has strong 2-D correlation: high only when x < 45 AND y > 55, else tiny!
        if x < 45.0 and y > 55.0:
            true_lp = 10.5
        elif x > 55.0 and y < 45.0:
            true_lp = 1.5
        else:
            true_lp = 6.0
        queries.append(q)
        base_logs.append(base_lp)
        true_logs.append(true_lp)
        sources.append(f"src_{i}")
    return queries, np.asarray(base_logs), np.asarray(true_logs), sources


def test_blindspot_sketch_resolves_2d_collision_and_leaves_golden_untouched(tmp_path: Path):
    sup_q, sup_base, sup_true, sup_src = _make_correlated_2d_queries(160, seed=101)
    test_q, test_base, test_true, _ = _make_correlated_2d_queries(80, seed=202)

    sig = (join_subgraph_signature(sup_q[0], database="demo"), filter_columns_signature(sup_q[0]))
    sketch = fit_blindspot_sketch(
        sup_q,
        sup_base,
        sup_true,
        database="demo",
        source_ids=sup_src,
        target_signatures=[sig],
        config=SketchFitConfig(min_samples=20),
    )

    assert len(sketch.entries) == 1
    entry = sketch.entries[0]
    assert entry.oof_mae_after < entry.oof_mae_before * 0.45

    # Compact serialization round-trip (< 20 KB)
    dest = tmp_path / "sketch.json"
    receipt = save_blindspot_sketch(dest, sketch)
    assert 0 < receipt["bytes"] < 20_000
    reloaded = load_blindspot_sketch(dest)

    # Unseen holdout 2-D queries drop error dramatically
    deltas, hits = predict_sketch_log_deltas(test_q, test_base, reloaded, database="demo")
    assert hits == len(test_q)
    before_p95 = float(np.percentile(np.exp(np.abs(test_base - test_true)), 95))
    after_p95 = float(np.percentile(np.exp(np.abs((test_base + deltas) - test_true)), 95))
    after_p50 = float(np.percentile(np.exp(np.abs((test_base + deltas) - test_true)), 50))
    assert before_p95 > 50.0
    assert after_p95 < before_p95 * 0.2
    assert after_p50 < 2.5

    # Non-blindspot / Golden queries receive EXACT 0.0 perturbation!
    golden_q = [
        parse_sql("SELECT COUNT(*) FROM t1, t3 WHERE t1.id = t3.t1_id AND t3.z >= 10"),
        parse_sql("SELECT COUNT(*) FROM t1, t2 WHERE t1.id = t2.t1_id AND t1.w >= 5"),
    ]
    golden_cards = np.array([1234.5, 6789.0])
    out_cards, g_hits = apply_blindspot_sketch_cards(golden_cards, golden_q, reloaded, database="demo")
    assert g_hits == 0
    assert np.array_equal(out_cards, golden_cards)


def test_blindspot_sketch_self_gates_pure_noise():
    rng = np.random.default_rng(7)
    sup_q, sup_base, _, sup_src = _make_correlated_2d_queries(80, seed=7)
    # Pure independent random noise unrelated to predicate values -> sketch MUST refuse enrollment!
    noisy_true = sup_base + rng.normal(0.0, 2.0, size=len(sup_q))
    sketch = fit_blindspot_sketch(sup_q, sup_base, noisy_true, database="demo", source_ids=sup_src)
    assert len(sketch.entries) == 0


def test_blindspot_sketch_pools_shared_filter_across_subgraphs(tmp_path: Path):
    """Shared colliding filter across w=1 and w=2 subgraphs pools into 1 entry with offsets."""
    rng = np.random.default_rng(42)
    queries, base_logs, true_logs = [], [], []
    for i in range(90):
        a = float(rng.uniform(10.0, 500.0))
        b = float(rng.uniform(10.0, 500.0))
        is_disjoint = (a > b + 60.0) or (b > a + 60.0)
        base_lp = float(rng.uniform(4.0, 8.5))
        t_w1 = 0.0 if is_disjoint else base_lp + 0.5
        t_w2 = 0.0 if is_disjoint else base_lp - 0.3
        q1 = parse_sql(f"SELECT COUNT(*) FROM f WHERE f.a >= {a:.1f} AND f.b <= {b:.1f}")
        q2 = parse_sql(f"SELECT COUNT(*) FROM f, d WHERE f.did = d.id AND f.a >= {a:.1f} AND f.b <= {b:.1f}")
        queries.extend([q1, q2])
        base_logs.extend([base_lp, base_lp])
        true_logs.extend([t_w1, t_w2])

    sketch = fit_blindspot_sketch(
        queries,
        np.asarray(base_logs),
        np.asarray(true_logs),
        database="demo",
        config=SketchFitConfig(min_samples=16, pool_by_filter_signature=True),
    )
    assert len(sketch.entries) == 1
    entry = sketch.entries[0]
    assert entry.join_subgraph_sig == "*"
    assert entry.subgraph_offsets is not None and len(entry.subgraph_offsets) == 2
    assert entry.oof_mae_after < entry.oof_mae_before * 0.5

    dest = tmp_path / "pooled.json"
    receipt = save_blindspot_sketch(dest, sketch)
    assert 0 < receipt["bytes"] < 20_000
    reloaded = load_blindspot_sketch(dest)
    assert reloaded.entries[0].subgraph_offsets == entry.subgraph_offsets

    # Unrelated Golden query gets exact 0.0 perturbation
    g_q = [parse_sql("SELECT COUNT(*) FROM f, d WHERE f.did = d.id AND d.flag = 1")]
    g_cards = np.array([500.0])
    out_cards, hits = apply_blindspot_sketch_cards(g_cards, g_q, reloaded, database="demo")
    assert hits == 0 and np.array_equal(out_cards, g_cards)
