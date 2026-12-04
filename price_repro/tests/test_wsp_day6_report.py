from copy import deepcopy
from hashlib import sha256
import json
from xml.etree import ElementTree

import pytest

from tools.wsp_day6_report import _ARMS, render_report


def _write(path, value):
    payload = json.dumps(value).encode()
    path.write_bytes(payload)
    return sha256(payload).hexdigest()


def _group(*, complete=True):
    baseline = dict(n=700, p50=1.1, p90=2, p95=4, p99=70, max=80)
    candidate = {**baseline, 'p99': 63}
    return {
        'q_error': {'baseline': baseline, 'candidate': candidate},
        'p_error': {'baseline': baseline, 'candidate': candidate} if complete else None,
        'native_coverage': {'expected': 700, 'verified': 700 if complete else 699, 'selected': 700,
                            'replay_refusals': 0 if complete else 1},
        'plan_regressions': 0 if complete else None,
        'plan_changes': 0 if complete else None,
        'safety': {'p50_ratio': 1, 'passed': True if complete else None},
    }


def test_render_bound_rehearsal_keeps_incomplete_points_out_and_labels_day5_separately(tmp_path):
    day5_path, plan_path, rehearsal_path = (tmp_path / name for name in ('day5.json', 'plan.json', 'rehearsal.json'))
    day5 = {'status': 'passed', 'manifest_sha256': 'same', 'model': 'deepseek-flash', 'sessions': {
        'positive': {'assessment': {'tool_calls': 30}},
        'negative': {'assessment': {'tool_calls': 7, 'provider_rounds': 8}},
    }}
    day5_hash = _write(day5_path, day5)
    plan = {'status': 'prepared', 'manifest_sha256': 'same', 'day5_report_sha256': day5_hash,
            'replay': {'rank': 8, 'approved_lambda': 0.1},
            'fixed_wsp': {'artifact': {'rank': 4}, 'lambda_percentile': 25},
            'lambda_sweep': {'0.1': {}, '1.0': {}}}
    plan_hash = _write(plan_path, plan)
    complete = {**{kind: _group() for kind in ('root', 'standalone_subquery', 'logical_subquery', 'golden')},
                'golden_domains': {'hockey': _group(), 'imdb': _group()}}
    incomplete = {**deepcopy(complete), 'golden': _group(complete=False)}
    rehearsal = {'status': 'incomplete', 'scope': 'val_judge', 'manifest_sha256': 'same',
                 'precommit_sha256': plan_hash, 'arms': {name: complete for name in _ARMS},
                 'lambda_sweep': {'0.1': complete, '1.0': incomplete}}
    _write(rehearsal_path, rehearsal)
    output = tmp_path / 'rendered'

    render_report(rehearsal_path, plan_path, day5_path, output)

    markdown = (output / 'report.md').read_text()
    assert 'Day 6 演练' in markdown and '1/2 个 λ 点' in markdown and '700/700（700，0）' in markdown
    assert 'Day 5 DeepSeek 诊断案例' in markdown and '## 冻结集本地诊断' not in markdown
    svg = ElementTree.parse(output / 'pareto.svg').getroot()
    plot_titles = [node.text for node in svg.findall('.//{http://www.w3.org/2000/svg}circle/{*}title')]
    assert plot_titles == ['λ=0.1，回退率 0%，P99 降幅 10%']

    final_path = tmp_path / 'final.json'
    diagnosis = {'cohorts': {'positive': {'decision': 'GO', 'reason_code': 'CONFIRMED', 'evidence': {}}},
                 'correct_cohorts': 1, 'scored_cohorts': 2, 'cohort_accuracy': 0.5}
    _write(final_path, {**rehearsal, 'scope': 'frozen_test', 'controls': diagnosis})
    final_output = tmp_path / 'rendered-final'
    render_report(final_path, plan_path, day5_path, final_output)
    final_markdown = (final_output / 'report.md').read_text()
    assert 'Day 6 终评' in final_markdown and '对照组判断命中 1/2（50%）' in final_markdown
    assert '## Day 5 DeepSeek 诊断案例' in final_markdown and '## 冻结集本地诊断' in final_markdown

    _write(rehearsal_path, {**rehearsal, 'precommit_sha256': 'unbound'})
    with pytest.raises(ValueError, match='mismatched'):
        render_report(rehearsal_path, plan_path, day5_path, tmp_path / 'unbound')


def independent_inputs(tmp_path, *, frozen=True, regression=False):
    from wsp_card.runs.gate3_run_final import _INDEPENDENT_RULES, _acceptance

    holdout, registration, patch = 'b' * 64, 'c' * 64, 'd' * 64
    selection = {'selected_attempt': 2, 'judge_attempts': 2, 'judge_rounds': [21, 25], 'patch_sha256': patch}
    day5 = {'status': 'passed', 'manifest_sha256': 'dev', 'model': 'deepseek-flash', 'sessions': {
        'positive': {'assessment': {'tool_calls': 28}, 'selection': selection},
        'negative': {'assessment': {'tool_calls': 6, 'provider_rounds': 7}},
    }}
    day5_path = tmp_path / 'day5.json'
    plan = {'status': 'prepared', 'manifest_sha256': 'dev', 'acceptance': _INDEPENDENT_RULES,
            'day5_report_sha256': _write(day5_path, day5), 'arms': {'day5': {'sha256': patch}},
            'replay': {'rank': {'blocks.5.feed_forward.net.2': 4, 'final_linear2': 1},
                       'approved_lambda': 1.0, 'lambda_unit': 'multiplier_for_both_approved_layer_lambdas',
                       'selected_attempt': 2, 'approved_patch_sha256': patch},
            'fixed_wsp': {'artifact': {'rank': 4}, 'lambda_percentile': 25},
            'lambda_sweep': {str(x): {} for x in _INDEPENDENT_RULES['lambda_multipliers']}}
    plan_path = tmp_path / 'plan.json'
    template = {**{kind: _group() for kind in ('root', 'standalone_subquery', 'logical_subquery', 'golden')},
                'golden_domains': {'hockey': _group(), 'imdb': _group()}, 'status': 'verified',
                'manifest_sha256': holdout if frozen else 'dev'}
    arms = {name: deepcopy(template) for name in _ARMS}
    arms['day5']['standalone_subquery']['q_error']['candidate']['p99'] = 31.5
    if regression:
        arms['day5']['golden']['plan_regressions'] = 1
    report = {'status': 'measured' if frozen else 'rehearsed', 'scope': 'frozen_test' if frozen else 'val_judge',
              'manifest_sha256': 'dev', 'precommit_sha256': _write(plan_path, plan), 'arms': arms,
              'lambda_sweep': {key: template for key in plan['lambda_sweep']}}
    if frozen:
        report.update(holdout_manifest_sha256=holdout, registration_sha256=registration, controls={
            'method': 'fixed_local_control_coverage_0.80_coherence_0.15_shared_shift',
            'correct_cohorts': 2, 'scored_cohorts': 2, 'cohort_accuracy': 1.0, 'cohorts': {
                'positive': {'decision': 'GO', 'reason_code': 'CONFIRMED', 'evidence': {}},
                'negative': {'decision': 'REJECT', 'reason_code': 'INPUT_FEATURE_BLINDSPOT', 'evidence': {}},
            }})
        report['acceptance'] = _acceptance(report)
    evaluation = tmp_path / 'evaluation.json'
    _write(evaluation, report)
    return evaluation, plan_path, day5_path


@pytest.mark.parametrize('regression', [False, True])
def test_independent_report_displays_locked_scope_lineage_ablation_and_strict_verdict(tmp_path, regression):
    paths = independent_inputs(tmp_path, regression=regression)
    render_report(*paths, tmp_path / 'out')
    markdown = (tmp_path / 'out/report.md').read_text()
    assert markdown.startswith('# WSP-Card Day 6 同域五表新冻结终评\n')
    assert 'Baseball B' not in markdown and '计划回退率低于 1%' not in markdown
    assert ('**严格终评未通过。**' if regression else '**严格终评通过。**') in markdown
    assert ('| Golden 计划回退为零，Q-error P50 与原版之比不超过 1.01 | '
            + ('未通过' if regression else '通过') + ' |') in markdown
    if regression:
        assert '| Day 5 DeepSeek WSP | 1.1 | 1 | 1/700 | 0 | 63 | 未通过 |' in markdown
    assert '第 21 和第 25 个模型回合' in markdown and '第 2 次提案入选' in markdown
    assert '600 条 Baseball 五表根查询、600 条独立真子查询' in markdown
    assert '全簇共享偏移恢复率' in markdown and '匹配消融' in markdown
    assert '双层各自批准的 λ 同乘一个倍率' in markdown and '`final_linear2` 秩 1' in markdown
    assert all(f'`{c * 64}`' in markdown for c in 'bcd')
    svg = (tmp_path / 'out/pareto.svg').read_text()
    assert 'λ 倍率=1，' in svg and 'Baseball 同域五表独立冻结集' in svg


def test_independent_rehearsal_preserves_development_scope_and_withholds_formal_verdict(tmp_path):
    paths = independent_inputs(tmp_path, frozen=False)
    render_report(*paths, tmp_path / 'out')
    markdown = (tmp_path / 'out/report.md').read_text()
    assert 'Day 6 演练' in markdown and 'Baseball A 验证集' in markdown
    assert '预注册终评规则' in markdown and '第 2 次提案入选' in markdown
    assert '**严格终评' not in markdown and '新冻结清单 SHA-256' not in markdown


@pytest.mark.parametrize('corrupt', ['verdict', 'manifest', 'registration', 'selected_round'])
def test_independent_report_rejects_inconsistent_verdict_scope_or_patch(tmp_path, corrupt):
    evaluation, plan_path, day5 = independent_inputs(tmp_path)
    report = json.loads(evaluation.read_text())
    if corrupt == 'verdict':
        report['acceptance']['passed'] = False
    elif corrupt == 'manifest':
        report['arms']['price']['manifest_sha256'] = 'dev'
    elif corrupt == 'registration':
        del report['registration_sha256']
    else:
        plan = json.loads(plan_path.read_text())
        plan['replay']['selected_attempt'] = 1
        report['precommit_sha256'] = _write(plan_path, plan)
    _write(evaluation, report)
    with pytest.raises(ValueError):
        render_report(evaluation, plan_path, day5, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_independent_empty_control_witness_only_fails_diagnosis(tmp_path):
    from wsp_card.runs.gate3_run_final import _acceptance

    evaluation, plan, day5 = independent_inputs(tmp_path)
    report = json.loads(evaluation.read_text())
    for arm in report['arms'].values():
        arm['signed_controls'] = {'positive': {'distinct_subqueries': 2, 'q_error': _group()['q_error']},
                                  'negative': {'distinct_subqueries': 0, 'q_error': {}}}
    report.update(status='incomplete', controls={'status': 'incomplete'})
    report['acceptance'] = _acceptance(report)
    _write(evaluation, report)
    render_report(evaluation, plan, day5, tmp_path / 'out')
    markdown = (tmp_path / 'out/report.md').read_text()
    assert '主方法、四组基线和全部 λ 点均已完成原生裁判核验。' in markdown
    assert '原生裁判覆盖不完整' not in markdown
    assert '**严格终评未通过。**' in markdown and '冻结集本地诊断' in markdown
    assert '| Day 5 DeepSeek WSP | 2 | 63 | 0 | — |' in markdown and '缺少诊断见证' in markdown
    assert '独立子查询 Q-error P99 从 70 变为 31.5' in markdown
