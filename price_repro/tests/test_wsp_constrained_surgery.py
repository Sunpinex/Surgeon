import math
from types import SimpleNamespace

import torch

from wsp_card.runs.gate1_constrained_surgery import _guard_intervals, _log_q_interval


def _scores(cardinalities):
    return 1 + torch.log1p(torch.tensor(cardinalities, dtype=torch.float64))


def test_native_guards_allow_the_entire_floor_one_q_error_region():
    score = _scores([0.2, 10.0])
    truth_log = torch.tensor([math.log(50), math.log(50)], dtype=torch.float64)
    lower, _ = _log_q_interval(score, truth_log, _scores([100, 1000]), 1.0)
    torch.testing.assert_close(lower, torch.tensor([1.0, score[1]], dtype=torch.float64))


def test_protected_collision_is_an_exact_native_score_constraint():
    rows = [
        SimpleNamespace(statement_id="collision", baseline=0.2, upper_bound=100,
                        record=SimpleNamespace(true_log_card=math.log(50))),
        SimpleNamespace(statement_id="severe", baseline=10.0, upper_bound=60,
                        record=SimpleNamespace(true_log_card=math.log(50))),
    ]
    scores = _scores([0.2, 10.0])
    lower, upper = _guard_intervals(rows, scores, {"collision"})
    torch.testing.assert_close(lower, torch.zeros_like(scores))
    torch.testing.assert_close(upper, torch.tensor([0.0, math.log1p(60) - math.log1p(10)], dtype=torch.float64))
