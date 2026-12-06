import ast

import numpy as np
import pytest

from wsp_card.agent import analysis


def test_soft_projection_binds_regularization_and_keys():
    cov = np.diag([0., 2., 4.])
    keys = np.arange(6.).reshape(3, 2)
    script = "publish('keys_out', np.soft_project(cov, keys, 2.))"
    _, out = analysis.run_script(script, {"cov": cov, "keys": keys})
    np.testing.assert_allclose(out["keys_out"], 2 * np.linalg.solve(cov + 2 * np.eye(3), keys))
    with pytest.raises(analysis.AnalysisRejected):
        analysis.run_script(script.replace("2.", "0."), {"cov": cov, "keys": keys})


def test_svd_and_solve_publish_only_local_arrays():
    matrix = np.array([[1., 2.], [0., 3.], [1., 0.]])
    code = """
A = STORE['matrix']
U, S, Vt = np.linalg.svd(A, full_matrices=False)
solution = np.linalg.solve(A.T @ A + np.eye(2, dtype=np.float64), A.T @ np.array([1., 2., 3.]))
print(A.shape, S)
publish('left', U[:, :1])
publish('solution', solution)
"""
    stdout, outputs = analysis.run_script(code, {"matrix": matrix})
    assert stdout.startswith("(3, 2) [") and stdout.endswith("]\n")
    expected = np.linalg.solve(matrix.T @ matrix + np.eye(2), matrix.T @ [1., 2., 3.])
    np.testing.assert_allclose(outputs["solution"], expected)
    assert outputs["left"].shape == (3, 1)
    assert all(not array.flags.writeable for array in outputs.values())
    np.testing.assert_array_equal(matrix, [[1, 2], [0, 3], [1, 0]])


def test_torch_matrix_product_and_boolean_selection():
    matrix = np.arange(12., dtype=np.float64).reshape(4, 3)
    code = """
A = STORE['A']
mask = (A[:, 0] >= 3.) & (A[:, 0] < 9.)
B = A[mask]
product = torch.mm(B, B.T)
print(torch.sum(mask), np.linalg.norm(product))
publish('cross_product', product)
"""
    stdout, outputs = analysis.run_script(code, {"A": matrix})
    assert stdout.startswith("2 ")
    np.testing.assert_allclose(outputs["cross_product"], matrix[1:3] @ matrix[1:3].T)


def test_indexed_pairing_and_recovery_aggregates_stay_local():
    code = """
A = STORE['rows']
z = A[:, 0]
d = np.abs(z[:, None] - z[None, :]) + 100 * np.eye(A.shape[0])
match = np.argsort(d, axis=1)[:, 0]
publish('neighbor', np.arange(A.shape[0])[match])
key = A[match]
print(np.median(key[:, 1]), np.percentile(z, 25))
"""
    stdout, outputs = analysis.run_script(code, {"rows": np.array([[7, 1], [2, 2], [4, 3]])})
    assert stdout == "3.0 3.0\n"
    np.testing.assert_array_equal(outputs["neighbor"], [2, 2, 1])


def test_numpy_summary_and_local_index_operations():
    matrix = np.array([[3, 0, -2], [3, 0, 4]])
    code = """
A = STORE['matrix']
flat = np.ravel(A)
largest = np.argmax(flat)
last = flat[largest:largest + 1]
minima = np.argmin(A, 1, keepdims=True)
rows, columns = np.nonzero(A > 0)
coordinates = np.where(A > 0)
where_rows = coordinates[0]
unique, counts = np.unique(A, return_counts=True)
flags = np.ones(np.shape(A), dtype=np.bool_) | np.zeros(A.shape, dtype=np.bool_)
print(np.shape(A), A.size, np.sum(np.diag(A)), np.max(counts))
publish('last', last)
publish('minima', minima)
publish('rows', rows)
publish('columns', columns)
publish('where_rows', where_rows)
publish('selected', A[coordinates])
publish('selected_unpacked', A[rows, columns])
publish('unique', unique)
publish('counts', counts)
publish('diagonal_matrix', np.diag(A[0, :], k=1))
publish('flags', flags)
"""
    stdout, outputs = analysis.run_script(code, {"matrix": matrix})
    assert stdout == "(2, 3) 6 3 2\n"
    expected = {
        "last": [4], "minima": [[2], [1]], "rows": [0, 1, 1], "columns": [0, 0, 2],
        "where_rows": [0, 1, 1], "selected": [3, 3, 4], "selected_unpacked": [3, 3, 4],
        "unique": [-2, 0, 3, 4], "counts": [1, 2, 2, 1],
        "diagonal_matrix": np.diag(matrix[0, :], k=1), "flags": np.ones(matrix.shape, dtype=bool),
    }
    assert outputs.keys() == expected.keys()
    for name in expected:
        np.testing.assert_array_equal(outputs[name], expected[name])
        assert not outputs[name].flags.writeable


def test_float_store_indices_support_mixed_gather_with_bounded_slices():
    matrix = np.arange(24.).reshape(4, 3, 2)
    rows = np.array([3, -3, 0, 3])
    columns = np.array([2, 0])
    mask = np.array([True, False, True, False])
    code = """
X = STORE['data']
B = STORE['rows']
C = STORE['columns']
M = STORE['mask']
publish('rows_only', X[B])
publish('mixed', X[B, 0, :])
publish('sliced', X[1::2, C, 1])
publish('masked', X[M, 1, :])
"""
    _, outputs = analysis.run_script(code, {
        "data": matrix, "rows": rows.astype(np.float64), "columns": columns.astype(np.float64), "mask": mask,
    })
    np.testing.assert_array_equal(outputs["rows_only"], matrix[rows])
    np.testing.assert_array_equal(outputs["mixed"], matrix[rows, 0, :])
    np.testing.assert_array_equal(outputs["sliced"], matrix[1::2, columns, 1])
    np.testing.assert_array_equal(outputs["masked"], matrix[mask, 1, :])


@pytest.mark.parametrize("index", [0.5, -0.5, 2., -3., float(2**63)])
def test_float_advanced_index_rejects_fractional_or_out_of_bounds_values(index):
    with pytest.raises(analysis.AnalysisRejected) as exc_info:
        analysis.run_script("print(data[rows, :].shape)", {"data": np.ones((2, 3)), "rows": np.array([index])})
    assert exc_info.value.code == "execution_rejected"


def test_mixed_index_checks_size_after_real_slice_and_keeps_selection_private():
    values = {"data": np.ones((2, 1024)), "rows": np.zeros(2_000)}
    stdout, _ = analysis.run_script("print(data[rows, :1].shape)", values)
    assert stdout == "(2000, 1)\n"
    with pytest.raises(analysis.AnalysisRejected) as exc_info:
        analysis.run_script("data[rows, :]", values)
    assert exc_info.value.code == "execution_rejected"
    with pytest.raises(analysis.AnalysisRejected) as exc_info:
        analysis.run_script("print(np.eye(3)[np.array([1.0]), :])", {})
    assert exc_info.value.code == "print_disclosure"


def test_declared_aliases_take_precedence_and_share_input_budget(monkeypatch):
    shared = np.array([1, 2])
    named = np.array([10, 20])
    third = np.array([100, 200])
    monkeypatch.setattr(analysis, "_MAX_INPUT_BYTES", shared.nbytes + named.nbytes + third.nbytes)
    stdout, _ = analysis.run_script(
        "ref = 'h3'\nprint(np.sum(STORE['h1']), np.sum(STORE['h2']), np.sum(STORE[ref]), np.sum(STORE['first']))",
        {"first": shared, "duplicate": shared, "h1": named, "third": third},
        handle_aliases={"h1": "first", "h2": "h1", "h3": "third"},
    )
    assert stdout == "30 30 300 3\n"
    with pytest.raises(ValueError, match=r"^invalid analysis handles$"):
        analysis.run_script("print(1)", {"first": shared}, handle_aliases={"h1": "undeclared"})
    with pytest.raises(analysis.AnalysisRejected):
        analysis.run_script("print(np.sum(STORE['h9']))", {"first": shared}, handle_aliases={"h1": "first"})


def test_bare_declared_handles_yield_to_local_assignments():
    values = {"signal": np.array([1, 2])}
    code = """
print(np.sum(signal))
signal, local = (5, 6)
print(signal, local, np.sum(STORE['signal']))
"""
    stdout, _ = analysis.run_script(code, values)
    assert stdout == "3\n5 6 3\n"
    with pytest.raises(analysis.AnalysisRejected) as exc_info:
        analysis.run_script("print(signal[0])", values)
    assert exc_info.value.code == "print_disclosure"
    with pytest.raises(analysis.AnalysisRejected):
        analysis.run_script("print(np.sum(h1))", values, handle_aliases={"h1": "signal"})


def test_bare_handle_reads_respect_rhs_and_nested_target_bindings():
    tree = ast.parse("""
source = source
shadow, (other, nested) = (1, (2, 3))
print(source, shadow, other, nested, still_visible)
if True:
    print(ignored)
""")
    aliases = {"source", "shadow", "other", "nested", "still_visible", "ignored"}
    assert analysis._bare_handle_reads(tree, aliases) == {"source", "still_visible"}


def test_checked_array_shorthand_and_scalar_calls():
    array = np.array([[1.1, 2.9], [3., 4.1]])
    code = """
A = STORE['data']
local = A.astype(np.int64).reshape(2, -1)
flags = (local > 2).any(axis=1)
totals = local.sum(1, keepdims=True)
print(len(A), float(local.mean()), int(local.sum()), flags, totals)
publish('converted', local.reshape((4,)))
"""
    stdout, outputs = analysis.run_script(code, {"data": array})
    assert stdout == "2 2.5 10 [False, True] [[3], [7]]\n"
    np.testing.assert_array_equal(outputs["converted"], [1, 2, 3, 4])
    assert outputs["converted"].dtype == np.int64
    assert not outputs["converted"].flags.writeable


def test_builtin_call_names_are_not_handle_reads():
    tree = ast.parse("print(int(data.mean()), len(data), float(1))")
    assert analysis._bare_handle_reads(tree, {"int", "len", "float", "data"}) == {"data"}


def test_scalar_helpers_and_builtin_dtype_spellings():
    array = np.array([0, 2, 2], dtype=np.int64)
    code = """
work = data.astype(float)
print(bool(work.any()), max(1, work.sum()), min(1, work.sum()), round(work.mean(), 2))
publish('work', work)
"""
    output, results = analysis.run_script(code, {"data": array})
    assert output == "True 4.0 1 1.33\n"
    assert results["work"].dtype == np.float64


@pytest.mark.parametrize(("code", "diagnostic"), [
    ("print(bool(data[0]))", "print_disclosure"),
    ("print(round(data[0], 1))", "print_disclosure"),
    ("print(max(0, data[0]))", "print_disclosure"),
    ("print(np.sum(missing))", "unbound_name"),
])
def test_scalar_helpers_preserve_disclosure_checks_and_report_missing_names(code, diagnostic):
    with pytest.raises(analysis.AnalysisRejected) as exc_info:
        analysis.run_script(code, {"data": np.array([1., 2.])})
    assert exc_info.value.code == diagnostic


def test_array_reduction_methods_and_bounded_joins():
    array = np.array([[1, 3], [2, 4]])
    code = """
A = STORE['data']
B = A + 10
joined = np.concatenate((A, B), axis=0)
stacked = np.stack([A, B], -1)
print(joined.min(), stacked.max(), (A > 0).all(), A.median())
publish('joined', joined)
publish('stacked', stacked)
"""
    stdout, outputs = analysis.run_script(code, {"data": array})
    assert stdout == "1 14 True 2.5\n"
    np.testing.assert_array_equal(outputs["joined"], np.concatenate((array, array + 10), axis=0))
    np.testing.assert_array_equal(outputs["stacked"], np.stack((array, array + 10), axis=-1))


@pytest.mark.parametrize(("expression", "diagnostic"), [
    ("print(np.concatenate((A, A)))", "print_disclosure"),
    ("print(np.stack([A, A]))", "print_disclosure"),
    ("np.concatenate((A, A[:, :1]), axis=0)", "execution_rejected"),
    ("np.stack((A, A[:, :1]))", "execution_rejected"),
    ("np.stack([A], axis=3)", "execution_rejected"),
    ("np.concatenate((A,), out=A)", "execution_rejected"),
    ("np.stack(np.nonzero(A))", "execution_rejected"),
    ("np.concatenate((" + "A," * 17 + "))", "execution_rejected"),
])
def test_join_validation_preserves_output_and_shape_limits(expression, diagnostic):
    code = "A = STORE['data']\n" + expression
    with pytest.raises(analysis.AnalysisRejected) as exc_info:
        analysis.run_script(code, {"data": np.ones((2, 2))})
    assert exc_info.value.code == diagnostic


@pytest.mark.parametrize("operation", ["concatenate", "stack"])
def test_join_checks_output_size_before_allocating(monkeypatch, operation):
    def fail_allocation(*args, **kwargs):
        pytest.fail("join allocated before checking its output shape")

    monkeypatch.setattr(analysis, "_MAX_ELEMENTS", 4)
    monkeypatch.setattr(analysis.np, operation, fail_allocation)
    interpreter = analysis._Interpreter({"data": np.ones(3)}, {})
    with pytest.raises(analysis.AnalysisRejected) as exc_info:
        interpreter.run(f"A = STORE['data']\nnp.{operation}((A, A))")
    assert exc_info.value.code == "execution_rejected"


@pytest.mark.parametrize(("code", "diagnostic"), [
    ("np.load('private value')", "unsupported_operation"),
    ("np.save('private value', STORE['data'])", "unsupported_operation"),
    ("STORE['data'].tofile('private value')", "unsupported_operation"),
    ("x = 1 if True else 2", "unsupported_syntax"),
    ("x =", "unsupported_syntax"),
    ("print(STORE['data'][0])", "print_disclosure"),
    ("print(np.nonzero(STORE['data']))", "print_disclosure"),
    ("print(np.where(STORE['data'] > 0)[0][0])", "print_disclosure"),
    ("print(np.arange(5)[np.where(STORE['data'] > 0)])", "print_disclosure"),
    ("print(np.argmax(STORE['data']))", "print_disclosure"),
    ("print(np.unique(STORE['data'], return_counts=True)[0])", "print_disclosure"),
    ("print(np.arange(5)[np.argmin(STORE['data'])])", "print_disclosure"),
    ("print(np.arange(5)[:np.asarray(STORE['data'][0], dtype=np.int64)])", "print_disclosure"),
    ("print(float(STORE['data'][0]))", "print_disclosure"),
    ("print(int(STORE['data'][0]))", "print_disclosure"),
    ("print(STORE['data'].astype(np.int64).reshape(-1))", "print_disclosure"),
    ("STORE['data'].sum(out=STORE['data'])", "execution_rejected"),
    ("len(np.asarray(1))", "execution_rejected"),
    ("float(STORE['data'])", "execution_rejected"),
    ("print(1 / 0)", "execution_rejected"),
    ("np.diag(np.ones(2), k=2_000)", "execution_rejected"),
    ("np.ones((5_000, 5_000), dtype=np.bool_)", "execution_rejected"),
    ("np.eye(512)[np.where(np.ones(512 * 10))]", "execution_rejected"),
])
def test_analysis_rejections_expose_only_fixed_diagnostics(code, diagnostic):
    with pytest.raises(analysis.AnalysisRejected, match=r"^analysis script rejected$") as exc_info:
        analysis.run_script(code, {"data": np.array([2, 1])})
    assert exc_info.value.code == diagnostic


def test_unknown_worker_diagnostic_fails_closed():
    assert analysis.AnalysisRejected("private detail").code == "execution_rejected"


@pytest.mark.parametrize("code", ["STORE['data'].astype(np.int64)", "int(STORE['data'][0])"])
def test_signed_integer_conversions_reject_overflow(code):
    with pytest.raises(analysis.AnalysisRejected) as exc_info:
        analysis.run_script(code, {"data": np.array([2**63], dtype=np.uint64)})
    assert exc_info.value.code == "execution_rejected"


def test_ast_budget_covers_prior_analysis_length_and_remains_bounded():
    stdout, _ = analysis.run_script("x = 1\n" * 145 + "print(x)", {})
    assert stdout == "1\n"
    with pytest.raises(analysis.AnalysisRejected) as exc_info:
        analysis.run_script("x = 1\n" * 193, {})
    assert exc_info.value.code == "node_limit"


@pytest.mark.parametrize("code", [
    "import os",
    "STORE['data'].backward()",
    "torch.optim.Adam(STORE['data'])",
    "np.load('private value')",
    "open('private value')",
    "print(STORE['data'][0])",
    "publish('data', STORE['data'])",
    "publish('local', STORE['data'])\npublish('local', STORE['data'])",
    "np.eye(100000)",
    "(STORE['data'][:, None] + STORE['data'][None, :])",
    "np.eye(1024)[np.arange(10000) * 0]",
])
def test_unsupported_access_raw_stdout_and_overlarge_allocations_fail_closed(code):
    with pytest.raises(ValueError, match=r"^analysis script rejected$"):
        analysis.run_script(code, {"data": np.ones(1500)})


def test_stdout_budget_limits_utf8_bytes_and_preserves_unicode():
    code = "\n".join(f'print("{"聚" * 120}")' for _ in range(10))
    stdout, outputs = analysis.run_script(code, {})
    assert 2900 < len(stdout.encode("utf-8")) <= 3000
    assert set(stdout) == {"聚", "\n"}
    assert outputs == {}


def test_input_contract_rejects_object_values_and_nonfinite_arrays():
    for invalid in (np.array([object()]), np.array([np.nan]), np.zeros((2_000_001,), dtype=np.bool_)):
        with pytest.raises(ValueError, match=r"^invalid analysis handles$"):
            analysis.run_script("print(1)", {"input": invalid})


def test_worker_deadline_fails_closed(monkeypatch):
    monkeypatch.setattr(analysis, "TIMEOUT_SECONDS", 0.01)
    with pytest.raises(TimeoutError, match=r"^analysis script exceeded 30 seconds$"):
        analysis.run_script("print(np.mean(STORE['data']))", {"data": np.ones(8192)})


def test_scalar_integer_arithmetic_dimensions_work_for_eye_arange_zeros_reshape():
    code = (
        "n = len(a) + len(b)\n"
        "e = np.eye(n)\n"
        "r = np.arange(n)\n"
        "z = np.zeros((1, n))\n"
        "w = r.reshape((1, n))\n"
        "print(e.shape, r.shape, z.shape, w.shape)\n"
    )
    out, _ = analysis.run_script(code, {"a": np.ones(3), "b": np.ones(2)})
    assert out.strip() == "(5, 5) (5,) (1, 5) (1, 5)"


def test_dual_kv_solve_matches_primal_and_dual_closed_forms():
    rng = np.random.default_rng(7)
    d_in, d_out = 8, 2
    # Test both dual branch (n < d_in) and primal branch (n >= d_in)
    for n in (4, 16):
        cov_raw = rng.normal(size=(d_in, 20))
        cov = (cov_raw @ cov_raw.T) / 20.0
        keys = rng.normal(size=(d_in, n))
        values = rng.normal(size=(d_out, n))
        lam = 0.05
        ridge_rel = 0.25
        code = "R = np.dual_kv_solve(cov, keys, vals, 0.05, 0.25)\npublish('R', R)"
        _, out = analysis.run_script(code, {"cov": cov, "keys": keys, "vals": values})
        p = lam * np.linalg.solve(cov + lam * np.eye(d_in), np.eye(d_in))
        pk = p @ keys
        mu = ridge_rel * float(np.sum(pk * pk))
        expected = (values @ pk.T) @ np.linalg.solve(pk @ pk.T + mu * np.eye(d_in), p)
        np.testing.assert_allclose(out["R"], expected, atol=1e-10, rtol=1e-10)


def test_bounded_for_loop_supports_up_to_16_iterations_and_rejects_excess():
    code = """
acc = 0.0
for k in range(4):
    acc = acc + float(np.mean(x[:, k]))
print(round(acc, 4))
"""
    x = np.arange(16., dtype=np.float64).reshape(4, 4)
    out, _ = analysis.run_script(code, {"x": x})
    assert out.strip() == "30.0"

    # Loop over 33 iterations exceeds _MAX_LOOP_ITERATIONS=32 and must be rejected
    with pytest.raises(analysis.AnalysisRejected):
        analysis.run_script("s = 0\nfor i in range(33):\n    s = s + i\nprint(s)", {})

    # Print disclosure guard remains active inside loops
    with pytest.raises(analysis.AnalysisRejected) as exc_info:
        analysis.run_script("for i in range(2):\n    print(x[i, 0])", {"x": x})
    assert exc_info.value.code == "print_disclosure"


