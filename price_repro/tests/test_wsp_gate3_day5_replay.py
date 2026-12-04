from hashlib import sha256
import ast
import numpy as np

import pytest

from wsp_card.runs.gate3_day5_replay import _projected_script, _read_bound, _replay_tools
from wsp_card.runs.gate3_day5_replay import _ScaleProjection
from wsp_card.agent.analysis import run_script


@pytest.mark.parametrize("scale", [None, 0.3, 1., 10.])
def test_balanced_projection_replay_applies_both_projections_and_preserves_the_rest(scale):
    code = ("keys = np.soft_project(cov, rhs, lam)\n"
            "r = np.soft_project(cov, keys, lam)\npublish('fit', 0.4 * r)")
    transform = _ScaleProjection(scale)
    tree = ast.fix_missing_locations(transform.visit(ast.parse(code)))
    cov = np.diag([2., 4.])
    args = {"cov": cov, "rhs": np.eye(2), "lam": np.asarray(0.5)}
    _, out = run_script(ast.unparse(tree), args)
    projection = np.eye(2) if scale is None else 0.5 * scale * np.linalg.inv(cov + 0.5 * scale * np.eye(2))
    np.testing.assert_allclose(out["fit"], 0.4 * projection @ projection)
    assert transform.count == 2


_CODE = """K = basis
lam = 0.1
I = np.eye(1024)
P = lam * np.linalg.solve(cov104 + lam * I, K)
right = P.T
left = -0.5 * (wt21 @ P)
publish('fL', left)
publish('fR', right)
"""


def test_projected_comparisons_change_only_lambda_or_projection():
    swept = _projected_script(_CODE, 0.01)
    ablation = _projected_script(_CODE, None)
    assert swept.replace("lam = 0.01", "lam = 0.1") == _CODE
    assert ablation.replace("P = K", "P = lam * np.linalg.solve(cov104 + lam * I, K)") == _CODE
    with pytest.raises(ValueError, match="expected projection"):
        _projected_script(_CODE.replace("lam = 0.1", "lam = 0.2"), 0.01)


def test_approved_input_rejects_changed_bytes_and_symlink(tmp_path):
    report = tmp_path / "report.json"
    canonical = b'{"status":"passed"}'
    checksum = sha256(canonical).hexdigest()
    report.write_bytes(canonical)
    assert _read_bound(report, checksum, 1024) == canonical
    symlink = tmp_path / "copy.json"
    symlink.symlink_to(report)
    with pytest.raises(ValueError, match="invalid approved"):
        _read_bound(symlink, checksum, 1024)
    report.write_bytes(b'{"status":"failed"}')
    with pytest.raises(ValueError, match="pinned digest"):
        _read_bound(report, checksum, 1024)


def test_replay_cannot_dispatch_a_merge():
    with pytest.raises(ValueError, match="unexpected pre-merge tool"):
        _replay_tools(None, [{"name": "apply_patch_and_judge", "arguments": {}, "result": {"status": "ok"}}])
