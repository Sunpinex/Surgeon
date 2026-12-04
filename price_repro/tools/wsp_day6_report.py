"""Render a Chinese Day 6 report from bound aggregate JSON receipts."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from xml.sax.saxutils import escape


_ARMS = {
    'price': '原版 PRICE', 'day5': 'Day 5 DeepSeek WSP', 'adamw': 'AdamW',
    'no_soft_nullspace': '无软零空间的 Day 5 消融', 'fixed_wsp': '无 LLM 的固定 WSP',
}
_SCOPES = {'val_judge': ('演练', 'Baseball A 验证集'), 'frozen_test': ('终评', 'Baseball B 冻结盲测集')}
_GROUPS = {'root': '根查询', 'standalone_subquery': '独立子查询', 'logical_subquery': '全部逻辑中间子查询'}
_QUANTILES = ('p50', 'p90', 'p95', 'p99', 'max')
_PALETTE = ('#026e67', '#2f559f', '#9e3e28', '#62339a', '#997710', '#b03372', '#41565e')
_STRICT_CHECKS = {
    'all_exact_replays': '五种方法及全部 λ 倍率的原生重放均达到完整覆盖',
    'standalone_q_p99_wins': '独立子查询 Q-error P99 严格低于其余四种方法',
    'root_q_p99_safe': '根查询 Q-error P99 不高于原版 PRICE',
    'root_p_p99_safe': '根查询真实 P-error P99 不高于原版 PRICE',
    'golden_safe': 'Golden 计划回退为零，Q-error P50 与原版之比不超过 1.01',
    'signed_diagnosis_correct': '签名阳性对照判为 GO，阴性对照以 INPUT_FEATURE_BLINDSPOT 拒诊',
}


def _read(path):
    payload = path.read_bytes()
    return json.loads(payload), sha256(payload).hexdigest()


def _fmt(value, digits=6):
    return '—' if value is None else f'{value:.{digits}g}'


def _percent(value):
    return '—' if value is None else f'{_fmt(value)}%'


def _table(header, rows):
    def line(values):
        return '| ' + ' | '.join(str(value) for value in values) + ' |'

    return '\n'.join((line(header), line(['---'] * len(header)), *(line(row) for row in rows)))


def _metrics(group, metric, arm='candidate'):
    return (group.get(metric) or {}).get(arm, {})


def _numbers(summary):
    return (summary.get('n', '—'), *(_fmt(summary.get(key)) for key in _QUANTILES))


def _coverage(group):
    counts = group['native_coverage']
    return (f"{counts['verified']}/{counts['expected']}"
            f"（{counts['selected']}，{counts['replay_refusals']}）")


def _covered(group):
    counts = group['native_coverage']
    return (counts['verified'] == counts['selected'] == counts['expected'] > 0
            and counts['replay_refusals'] == 0 and bool(_metrics(group, 'p_error')))


def _regressions(group):
    if not _covered(group):
        return '—'
    return f"{group['plan_regressions']}/{group['native_coverage']['verified']}"


def _case_studies(day5, report, independent=False):
    sessions = day5['sessions']
    positive = sessions['positive']['assessment']
    negative = sessions['negative']['assessment']
    lines = [
        '## Day 5 DeepSeek 诊断案例',
        '',
        f"模型为 `{day5['model']}`。下列结果来自 Day 5 签名支持集的两次独立盲态会话。",
        '',
        f"- 阳性会话用了 {positive['tool_calls']} 次工具调用，提交了通过四道裁判门禁的静态补丁。"
        '验收记录核验了因子来自支持集和完整 Golden 协方差。',
        f"- 阴性会话在第 {negative['provider_rounds']} 轮结束，共调用 {negative['tool_calls']} 次工具。"
        '验收记录核验了碰撞阈值、冲突表列、拒诊建议和零合并尝试。',
    ]
    if independent:
        selected = sessions['positive']['selection']
        times = selected['judge_rounds']
        lines.extend((
            f"- 阳性会话在第 {times[0]} 和第 {times[1]} 个模型回合分别提交完整补丁。"
            f"两次裁判均从原版权重开始，第二次提案可使用首次验证反馈。第 {selected['selected_attempt']} 次提案入选。",
            f"- 入选补丁 SHA-256 为 `{selected['patch_sha256']}`。",
        ))
        if score := selected.get('score'):
            lines.append(f"- 入选时 Baseball A 独立子查询 Q-error P99 为 {_fmt(score['subquery_q_p99'])}，"
                         f"根查询 P-error P99 为 {_fmt(score['root_p_p99'])}。")
    controls = report.get('controls')
    if controls and controls.get('status') == 'incomplete':
        lines.extend(('', '## 冻结集本地诊断', '', '本地对照诊断未取得完整回执。'))
    elif controls:
        rows = []
        for key, diagnosis in controls['cohorts'].items():
            cohort = {'positive': '阳性', 'negative': '阴性',
                      'positive_with_complete_controls': '阳性（有完整配对的子集）'}[key]
            evidence = diagnosis['evidence']
            rows.append((cohort, diagnosis['decision'], diagnosis['reason_code'],
                         _fmt(evidence.get('collision_index_III')), _fmt(evidence.get('max_layer_E5')),
                         _fmt(evidence.get('max_restore'))))
        method = ('本地诊断用原版 PRICE 检验对照覆盖、方向一致性和全簇共享偏移恢复率。'
                  if independent else '本地固定三道门禁用原版 PRICE 评估预先签名的阳性和阴性对照。')
        lines.extend(('', '## 冻结集本地诊断', '', method +
                      '本表的准确率以两个完整对照组为分母，Day 5 的 DeepSeek 会话另见上节。', '',
                      f"对照组判断命中 {controls['correct_cohorts']}/{controls['scored_cohorts']}"
                      f"（{_percent(100 * controls['cohort_accuracy'])}）。", '',
                      _table(('对照组', '决定', '原因', '碰撞率 III', '最大 E5', '最大恢复率'), rows)))
    elif report['scope'] == 'val_judge':
        lines.extend(('', '演练只包含验证集和 Golden，冻结集本地诊断指标留待正式终评。'))
    return lines


def _pareto(report):
    points = []
    for value, arm in sorted(report['lambda_sweep'].items(), key=lambda item: float(item[0])):
        lam = float(value)
        if not math.isfinite(lam) or lam <= 0:
            raise ValueError('lambda sweep requires positive finite values')
        subquery, golden = arm['standalone_subquery'], arm['golden']
        if _covered(subquery) and _covered(golden):
            base = _metrics(subquery, 'q_error', 'baseline')['p99']
            candidate = _metrics(subquery, 'q_error')['p99']
            risk = 100 * golden['plan_regressions'] / golden['native_coverage']['verified']
            points.append((lam, risk, 100 * (base - candidate) / base))
    return points


def _frontier(points):
    return {lam for lam, risk, gain in points if not any(
        other_risk <= risk and other_gain >= gain and (other_risk < risk or other_gain > gain)
        for _, other_risk, other_gain in points
    )}


def _plot(points, approved, heading, *, multiplier=False):
    x0, x1, y0, y1 = 106, 630, 445, 135
    risks = [risk for _, risk, _ in points]
    gains = [gain for _, _, gain in points]
    x_max = max(0.2, max(risks, default=0) * 1.12)
    low, high = min([0, *gains]), max([0, *gains])
    span = max(high - low, 0.001)
    low, high = low - 0.08 * span, high + 0.08 * span

    def x(risk):
        return x0 + risk / x_max * (x1 - x0)

    def y(gain):
        return y0 - (gain - low) / (high - low) * (y0 - y1)

    def label(px, py, value, cls='tick', anchor='start'):
        return f'<text x="{px:.2f}" y="{py:.2f}" class="{cls}" text-anchor="{anchor}">{escape(value)}</text>'

    def line(ax, ay, bx, by, cls):
        return f'<line x1="{ax:.2f}" y1="{ay:.2f}" x2="{bx:.2f}" y2="{by:.2f}" class="{cls}"/>'

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="990" height="528" viewBox="0 0 990 528"'
        ' role="img" aria-labelledby="title description">',
        '<title id="title">λ 帕累托对照</title>',
        '<desc id="description">独立子查询 Q-error P99 降幅与 Golden 计划回退率。右列给出各点的数值。</desc>',
        '<style>text{font-family:Noto Sans CJK SC,Arial,sans-serif;fill:#23313c}.title{font-size:25px;font-weight:700}'
        '.label{font-size:15px;font-weight:600}.tick{font-size:12px}.grid{stroke:#e3e8eb}'
        '.axis{stroke:#536773;stroke-width:1.2}.zero{stroke:#8e9b9f;stroke-dasharray:4 4}'
        '.front{stroke:#157655;stroke-width:2.2}</style>',
        '<rect width="990" height="528" fill="#fff"/>',
        '<rect x="682" y="124" width="274" height="320" rx="8" fill="#f4f7f8"/>',
        label(45, 49, 'λ 帕累托对照', 'title'), label(45, 76, heading),
        label(x0, 111, '独立子查询 Q-error P99 降幅（%）', 'label'),
        label((x0 + x1) / 2, 495, 'Golden 计划回退率（%）', 'label', 'middle'),
        label(702, 156, 'λ 倍率' if multiplier else 'λ'), label(856, 156, '回退率', anchor='end'),
        label(934, 156, 'P99 降幅', anchor='end'),
    ]
    for step in range(6):
        gx, gy = x_max * step / 5, low + (high - low) * step / 5
        parts.extend((line(x(gx), y0, x(gx), y1, 'grid'), line(x0, y(gy), x1, y(gy), 'grid'),
                      label(x(gx), y0 + 22, _fmt(gx, 3), anchor='middle'),
                      label(x0 - 14, y(gy) + 4, _fmt(gy, 3), anchor='end')))
    parts.extend((line(x0, y0, x1, y0, 'axis'), line(x0, y0, x0, y1, 'axis'), line(x0, y(0), x1, y(0), 'zero')))
    nondominated = _frontier(points)
    boundary = sorted({(risk, gain) for lam, risk, gain in points if lam in nondominated})
    for (risk1, gain1), (risk2, gain2) in zip(boundary, boundary[1:]):
        parts.append(line(x(risk1), y(gain1), x(risk2), y(gain2), 'front'))
    if not points:
        parts.append(label((x0 + x1) / 2, (y0 + y1) / 2, '没有同时通过两项覆盖核验的扫描点', 'label', 'middle'))
    for index, (lam, risk, gain) in enumerate(points):
        color = _PALETTE[index % len(_PALETTE)]
        row = 183 + index * 30
        px, py = x(risk), y(gain)
        value_name = 'λ 倍率' if multiplier else 'λ'
        title = f'{value_name}={_fmt(lam)}，回退率 {_percent(risk)}，P99 降幅 {_percent(gain)}'
        parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="5" fill="{color}" stroke="#fff">'
                     f'<title>{escape(title)}</title></circle>')
        suffix = (' ★' if lam in nondominated else '') + (' †' if lam == approved else '')
        parts.extend((f'<circle cx="707" cy="{row - 4}" r="4" fill="{color}"/>',
                      label(719, row, _fmt(lam) + suffix), label(856, row, _percent(risk), anchor='end'),
                      label(934, row, _percent(gain), anchor='end')))
    parts.extend((label(702, 419, '★ 帕累托前沿    † Day 5 批准值'), '</svg>'))
    return '\n'.join(parts) + '\n'


def _scope(report, plan):
    if report['scope'] == 'frozen_test' and 'acceptance' in plan:
        return '同域五表新冻结终评', 'Baseball 同域五表独立冻结集'
    return _SCOPES[report['scope']]


def _strict_protocol(report, plan, day5):
    rules = plan['acceptance']
    if (rules.get('domain') != 'baseball' or rules.get('relations_per_root') != 5
            or not all(type(rules.get(key)) is int and rules[key] > 0
                       for key in ('roots', 'distinct_proper_subqueries', 'golden_hockey', 'golden_imdb'))
            or rules.get('exact_native_coverage_required') is not True):
        raise ValueError('unsupported independent holdout protocol')
    replay = plan['replay']
    selected = day5['sessions']['positive']['selection']
    rounds = selected.get('judge_rounds')
    if (selected.get('judge_attempts') != 2 or not isinstance(rounds, list) or len(rounds) != 2
            or not all(type(t) is int for t in rounds) or not 1 <= rounds[0] < rounds[1]
            or selected.get('selected_attempt') not in (1, 2) or replay['selected_attempt'] != selected['selected_attempt']
            or not re.fullmatch('[0-9a-f]{64}', selected.get('patch_sha256', ''))
            or replay['approved_patch_sha256'] != selected['patch_sha256']
            or plan['arms']['day5']['sha256'] != selected['patch_sha256']
            or not isinstance(replay['rank'], dict) or len(replay['rank']) < 2
            or replay.get('lambda_unit') != 'multiplier_for_both_approved_layer_lambdas'
            or sorted(map(float, plan['lambda_sweep'])) != sorted(rules['lambda_multipliers'])
            or replay['approved_lambda'] != 1):
        raise ValueError('inconsistent two-round patch provenance or lambda multipliers')
    if report['scope'] == 'val_judge':
        if 'acceptance' in report:
            raise ValueError('rehearsal carries a frozen acceptance verdict')
        return
    verdict = report.get('acceptance') or {}
    checks = verdict.get('checks')
    if (type(checks) is not dict or checks.keys() != _STRICT_CHECKS.keys()
            or any(type(v) is not bool for v in checks.values()) or verdict.get('passed') is not all(checks.values())
            or (verdict['passed'] and report['status'] != 'measured')
            or any(not re.fullmatch('[0-9a-f]{64}', report.get(k, ''))
                   for k in ('registration_sha256', 'holdout_manifest_sha256'))
            or any(arm.get('manifest_sha256') != report['holdout_manifest_sha256']
                   for arm in (*report['arms'].values(), *report['lambda_sweep'].values()))):
        raise ValueError('invalid independent frozen verdict or holdout binding')


def _markdown(report, plan, day5, points):
    mode, scope = _scope(report, plan)
    independent = 'acceptance' in plan
    complete = report['status'] in {'measured', 'rehearsed'}
    if independent:
        complete = all(arm.get('status') == 'verified' for arm in
                       (*report['arms'].values(), *report['lambda_sweep'].values()))
    summary = '主方法、四组基线和全部 λ 点均已完成原生裁判核验。' if complete else '原生裁判覆盖不完整。'
    lines = [f'# WSP-Card Day 6 {mode}', '', f'本报告评估 {scope}，并使用 Hockey 与 IMDB Golden 核验回退。{summary}', '']
    if independent:
        rules = plan['acceptance']
        multipliers = '、'.join(_fmt(x) for x in rules['lambda_multipliers'])
        lines.extend(('## 预注册终评规则', '',
                      f"预先锁定 {rules['roots']} 条 Baseball 五表根查询、{rules['distinct_proper_subqueries']} 条"
                      f"独立真子查询，以及 Hockey {rules['golden_hockey']} 条和 IMDB {rules['golden_imdb']} 条 Golden。",
                      f"主方法、四个对照和 λ 倍率 {multipliers} 在查看新冻结结果前确定。"
                      f"配置 SHA-256 为 `{report['precommit_sha256']}`。", ''))
        if report['scope'] == 'frozen_test':
            verdict = report['acceptance']
            lines.extend(('**严格终评通过。**' if verdict['passed'] else '**严格终评未通过。**', '',
                          f"登记回执 SHA-256 为 `{report['registration_sha256']}`。"
                          f"新冻结清单 SHA-256 为 `{report['holdout_manifest_sha256']}`。", '',
                          _table(('预注册条件', '实测判定'), [
                              (label, '通过' if verdict['checks'][key] else '未通过')
                              for key, label in _STRICT_CHECKS.items()]), ''))
        else:
            lines.extend(('本次仅演练验证集和 Golden。正式终评要求同时满足以下条件。', '',
                          *[f'- {label}。' for label in _STRICT_CHECKS.values()], ''))
    main = report['arms']['day5']
    subqueries = main['standalone_subquery']
    if _covered(subqueries):
        baseline = _metrics(subqueries, 'q_error', 'baseline')['p99']
        candidate = _metrics(subqueries, 'q_error')['p99']
        difference = 100 * (candidate - baseline) / baseline
        message = (f'Day 5 补丁的独立子查询 Q-error P99 从 {_fmt(baseline)} 变为 {_fmt(candidate)}'
                   f'（相对变化 {_percent(difference)}）。')
        if _covered(main['golden']):
            message += f"Golden 计划回退 {_regressions(main['golden'])}。"
        lines.extend((message, ''))
    if report['scope'] == 'frozen_test' and not independent:
        findings = []
        if not complete:
            findings.append('至少一组的原生 P-error 覆盖不完整')
        if _covered(subqueries):
            p99 = _metrics(subqueries, 'q_error')['p99']
            rivals = [_ARMS[key] for key, arm in report['arms'].items()
                      if key != 'day5' and _covered(arm['standalone_subquery'])
                      and _metrics(arm['standalone_subquery'], 'q_error')['p99'] < p99]
            if rivals:
                findings.append(f"独立子查询 P99 高于{'、'.join(rivals)}")
        if _covered(main['golden']) and main['golden']['plan_regressions'] > 0:
            findings.append('Day 5 补丁出现 Golden 计划回退')
        controls = report.get('controls', {})
        if controls.get('status') == 'incomplete':
            findings.append('冻结集本地诊断缺少完整回执')
        elif controls.get('cohort_accuracy', 1) < 1:
            findings.append('冻结集本地诊断至少有一个对照组判断与签名预期不符')
        if findings:
            lines.extend(('**终评未通过。** ' + '。'.join(findings) + '。', ''))
    lines.extend(('## Q-error', ''))
    q_rows, p_rows, coverage, golden_rows, control_rows = [], [], [], [], []
    for key, label in _ARMS.items():
        arm = report['arms'][key]
        for group_key, name in _GROUPS.items():
            group = arm[group_key]
            q_rows.append((label, name, *_numbers(_metrics(group, 'q_error'))))
            if group_key != 'logical_subquery':
                p_rows.append((label, name, *_numbers(_metrics(group, 'p_error') if _covered(group) else {})))
        golden, domains = arm['golden'], arm['golden_domains']
        coverage.append((label, _coverage(arm['root']), _coverage(arm['standalone_subquery']),
                         _coverage(domains['hockey']), _coverage(domains['imdb'])))
        safety = golden['safety']
        golden_pass = safety.get('passed')
        if independent:
            golden_pass = (golden['plan_regressions'] == 0 and safety['p50_ratio'] <= 1.01) if _covered(golden) else None
        golden_rows.append((label, _fmt(_metrics(golden, 'q_error').get('p50')), _fmt(safety.get('p50_ratio')),
                            _regressions(golden), _fmt(golden['plan_changes']) if _covered(golden) else '—',
                            _fmt(_metrics(golden, 'p_error').get('p99')) if _covered(golden) else '—',
                            {True: '通过', False: '未通过', None: '未核验'}[golden_pass]))
        if 'signed_controls' in arm:
            positive, negative = (arm['signed_controls'][side] for side in ('positive', 'negative'))
            control_rows.append((label, positive['distinct_subqueries'], _fmt(_metrics(positive, 'q_error').get('p99')),
                                 negative['distinct_subqueries'], _fmt(_metrics(negative, 'q_error').get('p99'))))
    metrics_header = ('方法', '查询范围', '样本数', 'P50', 'P90', 'P95', 'P99', '最大值')
    if independent:
        ranks = '、'.join(f'`{layer}` 秩 {rank}' for layer, rank in plan['replay']['rank'].items())
        sweep_text = (f'入选补丁的逐层秩为 {ranks}。扫描将双层各自批准的 λ 同乘一个倍率，1 倍重现入选补丁。'
                      '匹配消融在同一提案中把两层的全部软零空间投影替换为恒等映射，并重算因子。')
        golden_rule = '新冻结安全门禁要求计划回退为零，Q-error P50 与原版之比不超过 1.01。'
    else:
        sweep_text = (f"扫描沿用 Day 5 的秩 {plan['replay']['rank']} 方向和切除强度。"
                      f"批准值为 λ = {_fmt(plan['replay']['approved_lambda'])}。")
        golden_rule = '安全门禁要求 Q-error P50 增幅不超过 1%，且计划回退率低于 1%。'
    lines.extend((_table(metrics_header, q_rows), '', '全部逻辑中间子查询按在父查询中的出现次数计入。', '',
                  '## P-error 与原生裁判覆盖', '', _table(metrics_header, p_rows), '',
                  '覆盖单元格依次给出「已核验/预期（已选入，重放拒绝）」。仅在严格覆盖达标时报告 P-error 和计划回退。', '',
                  _table(('方法', 'Baseball 根查询', 'Baseball 独立子查询', 'Hockey Golden', 'IMDB Golden'), coverage), '',
                  '## Golden 回退', '',
                  _table(('方法', 'Q-error P50', 'P50 / 原版', '回退数 / 总数', '变更计划数', 'P-error P99', '安全门禁'), golden_rows), '',
                  '回退指同一查询的候选计划在真基数下的成本较原版增加超过 5%。' + golden_rule, '',
                  '## λ 帕累托对照', '',
                  sweep_text + f"固定 WSP 用秩 {plan['fixed_wsp']['artifact']['rank']} 和 Golden 正特征值的第 "
                  f"{plan['fixed_wsp']['lambda_percentile']} 百分位。", '',
                  f"{len(points)}/{len(report['lambda_sweep'])} 个 λ 点同时具备独立子查询及 Golden 的严格原生覆盖。"
                  'P99 降幅以同一批独立子查询的原版 PRICE 为分母，正数表示改善。', '',
                  '![λ 帕累托对照](pareto.svg)', '', *_case_studies(day5, report, independent)))
    if control_rows:
        lines.extend(('', '冻结集签名对照上的 Q-error 由各方法的预测分数计算。', '',
                      _table(('方法', '阳性子查询数', '阳性 P99', '阴性子查询数', '阴性 P99'), control_rows)))
        if independent and any(row[1] == 0 or row[3] == 0 for row in control_rows):
            lines.extend(('', '样本数为 0 的签名对照缺少诊断见证，其 P99 无可用数值。'))
    return '\n'.join(lines) + '\n'


def render_report(evaluation, precommit, day5_receipt, output):
    report, _ = _read(Path(evaluation))
    plan, plan_hash = _read(Path(precommit))
    day5, day5_hash = _read(Path(day5_receipt))
    valid_status = {'val_judge': {'rehearsed', 'incomplete'}, 'frozen_test': {'measured', 'incomplete'}}
    if (report.get('status') not in valid_status.get(report.get('scope'), ())
            or plan.get('status') != 'prepared' or day5.get('status') != 'passed'
            or report.get('precommit_sha256') != plan_hash or plan.get('day5_report_sha256') != day5_hash
            or report.get('manifest_sha256') != plan.get('manifest_sha256')
            or day5.get('manifest_sha256') != plan.get('manifest_sha256')
            or set(report.get('arms', {})) != set(_ARMS)
            or set(report.get('lambda_sweep', {})) != set(plan.get('lambda_sweep', {}))):
        raise ValueError('mismatched Day 6 evaluation, precommit or Day 5 aggregate receipt')
    independent = 'acceptance' in plan
    if independent:
        _strict_protocol(report, plan, day5)
    elif 'acceptance' in report or 'holdout_manifest_sha256' in report or 'registration_sha256' in report:
        raise ValueError('independent result lacks preregistered rules')
    points = _pareto(report)
    mode, scope = _scope(report, plan)
    plot = _plot(points, plan['replay']['approved_lambda'], f'Day 6 {mode} · {scope}', multiplier=independent)
    markdown = _markdown(report, plan, day5, points)
    output = Path(output)
    output.mkdir(mode=0o700, parents=True)
    (output / 'pareto.svg').write_text(plot, encoding='utf-8')
    (output / 'report.md').write_text(markdown, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('evaluation', 'precommit', 'day5', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    render_report(args.evaluation, args.precommit, args.day5, args.output)


if __name__ == '__main__':
    main()
