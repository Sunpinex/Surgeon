"""Validate and summarize the seven paired PostgreSQL observations for the Golden regression."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from cardest_doctor.framework.pg_audit import digest
from .runtime_plan import _execution_summary


ARMS = ('baseline', 'candidate')
BLOCK_BYTES = 8192  # BLCKSZ of the pinned 13.1 build


def read(path):
    return json.loads(path.read_bytes())


def ratio_pct(baseline, candidate):
    return (candidate / baseline - 1) * 100


def compare(pairs, key):
    b = [p['baseline'][key] for p in pairs]
    c = [p['candidate'][key] for p in pairs]
    ratios = [y / x for x, y in zip(b, c) if x > 0]
    return {'baseline_median': median(b), 'candidate_median': median(c),
            'median_paired_delta': median(y-x for x, y in zip(b, c)),
            'median_paired_ratio': median(ratios) if len(ratios) == len(b) else None}


def redact(node):
    drop = {'Alias','Schema','Output','Filter','Index Cond','Recheck Cond','Join Filter',
            'Hash Cond','Merge Cond','Group Key','Sort Key','Presorted Key','Plans'}
    result = {k:v for k,v in node.items() if k not in drop}
    if 'Plans' in node:
        result['Plans'] = [redact(child) for child in node['Plans']]
    return result


def analyze(folder, receipt_path):
    receipt = read(receipt_path)
    pinned = receipt_path.with_suffix('.sha256').read_text().strip()
    if digest(receipt) != pinned:
        raise ValueError('Invalid receipt digest')
    pairs, redacted = [], []
    focus = None
    for i in range(7):
        pair = {'pair':i,'phase':'warmup' if not i else 'measured'}
        times = {}
        for arm in ARMS:
            file = folder / f'{i}.{arm}.json'
            raw = read(file)
            if (raw['receipt'], raw['pair'], raw['arm'], raw['phase']) != (pinned, i, arm, pair['phase']):
                raise ValueError(f'Unexpected observation binding: {file.name}')
            if focus is None:
                focus = raw['key']
            if raw['key'] != focus or focus not in receipt['rows']['golden']:
                raise ValueError('Focus report accepts one public Golden key only')
            row = receipt['rows']['golden'][focus]
            times[arm] = datetime.fromisoformat(raw['utc'])
            item = pair[arm] = {'status':raw['status'], 'wall_ms':raw['wall_ms']}
            if item['status'] != 'ok':
                raise ValueError(f'Incomplete or censored focus measurement: {file.name}; use cohort report for censored data')
            doc = raw['explain']
            expected = row['plans'][arm]['selected']
            truth = row['cards']['truth'][row['cards']['root_key']]
            measured = _execution_summary(doc, expected, truth)
            item.update(execution_ms=measured['execution_ms'], planning_ms=measured['planning_ms'],
                        count_witness=measured['count_witness'], io_ms=measured['io_ms'])
            for kind in ('Shared Read Blocks','Shared Hit Blocks','Temp Read Blocks','Temp Written Blocks'):
                item[kind] = measured['buffers'][kind]
            nodes = measured['nodes']
            for k, prop in [('workers_launched','workers_launched'),('workers_planned','workers_planned')]:
                item[k] = sum(n.get(prop,0) for n in nodes)
            item['hash_max_batches'] = max(n.get('Hash Batches',0) for n in nodes)
            ix = [n for n in nodes if n['type']=='Index Only Scan']
            item['index_only_loops'] = sum(n['loops'] for n in ix)
            item['heap_fetches'] = sum(n['Heap Fetches'] for n in ix)
            item['index_only_details'] = [{k:n[k] for k in ('path','loops','rows_per_loop','workers','Heap Fetches') if k in n} for n in ix]
            redacted.append({'arm':arm,'pair':i,'phase':pair['phase'],'source_sha256':sha256(file.read_bytes()).hexdigest(),
                             'utc':raw['utc'],'wall_ms':raw['wall_ms'],
                             'observation':{'Planning Time':doc['Planning Time'],'Execution Time':doc['Execution Time'],
                                            'Plan':redact(doc['Plan']),'Planning':doc.get('Planning')}})
        pair['first_arm'] = min(times, key=times.get)
        if pair['first_arm'] != ('baseline' if i == 0 or i % 2 else 'candidate'):
            raise ValueError('Focus arm order differed from recorded crossover protocol')
        b, c = (pair[a]['execution_ms'] for a in ARMS)
        pair['delta_ms'] = c-b
        pair['delta_pct'] = ratio_pct(b,c)
        pairs.append(pair)
    observed = pairs[1:]
    keys = ('execution_ms','planning_ms','wall_ms','Shared Hit Blocks','Shared Read Blocks',
            'Temp Read Blocks','Temp Written Blocks','hash_max_batches','index_only_loops','heap_fetches')
    metrics = {k:compare(observed,k) for k in keys}
    row = receipt['rows']['golden'][focus]
    costs = {arm:{'native_selection_cost':v['selected']['Plan']['Total Cost'],'true_card_recost':v['true_cost'],
                  'p_error':v['true_cost']/row['plans']['truth']['true_cost']} for arm,v in row['plans'].items()}
    measured_pct = 100*(metrics['execution_ms']['median_paired_ratio']-1)
    return {'query':focus, 'split':'golden', 'receipt_sha256':pinned, 'block_bytes':BLOCK_BYTES,
            'measured_pairs':6,'warmup_pairs':1,'positive_execution_deltas':sum(p['delta_ms']>0 for p in observed),
            'native_costs':costs, 'true_card_cost_increase_pct':ratio_pct(costs['baseline']['true_card_recost'],costs['candidate']['true_card_recost']),
            'observed_median_execution_increase_pct':measured_pct, 'metrics':metrics, 'pairs':pairs,
            'root_cardinality':{k:row['cards'][k][row['cards']['root_key']] for k in ('truth','baseline','candidate')},
            'scope':'precomputed estimates; wall time excludes model inference; post-warmup paired execution times',
            'evidence_file':'actual_plans_redacted.jsonl'},redacted


def markdown(s):
    pairs = s['pairs']
    m = s['metrics']
    e = m['execution_ms']
    costs = s['native_costs']
    cards = s['root_cardinality']
    lines=[f"# Golden 查询 {s['query']} 的配对执行结果",'',
      f"在 PostgreSQL 13.1 上，候选计划的 6 组配对执行中有 **{s['positive_execution_deltas']} 组更慢**。逐组计算候选与基线的执行时间比值，其中位数对应 **{s['observed_median_execution_increase_pct']:+.2f}%**，配对耗时差中位数为 **{e['median_paired_delta']:+.1f} ms**。按真实子计划基数重算的优化器成本变化为 **{s['true_card_cost_increase_pct']:+.4f}%**。成本以 PostgreSQL 代价单位表示。",'',
      '| 配对 | 先执行 | 基线执行时间（ms） | 候选执行时间（ms） | 耗时差（ms） | 比值变化 |',
      '|---|---|---:|---:|---:|---:|']
    for p in pairs:
        lines.append(f"| {'预热（排除）' if not p['pair'] else p['pair']} | {'基线' if p['first_arm']=='baseline' else '候选'} | {p['baseline']['execution_ms']:,.1f} | {p['candidate']['execution_ms']:,.1f} | {p['delta_ms']:+,.1f} | {p['delta_pct']:+.2f}% |")
    lines+=['','每组在同一个 Golden 查询上分别执行两种估计选出的计划，正式轮次按组交替顺序。服务端执行时间取自 `EXPLAIN ANALYZE`。此轮使用预先计算的基数，客户端往返与规划时间单独记录。','',
      '| PostgreSQL 指标 | 基线 | 候选 | 配对差中位数 |','|---|---:|---:|---:|']
    for k,label,unit in [('execution_ms','服务端执行（ms）',1),('planning_ms','规划（ms）',1),('wall_ms','客户端往返（ms）',1),
      ('Shared Read Blocks','共享缓冲区读入（GiB）',8192/2**30),('Shared Hit Blocks','共享缓冲命中（百万块次）',1e-6),
      ('Temp Read Blocks','临时文件读（GiB）',8192/2**30),('Temp Written Blocks','临时文件写（GiB）',8192/2**30),
      ('hash_max_batches','单个哈希节点最大批次数',1),('index_only_loops','Index Only Scan 累计调用（loops）',1),('heap_fetches','Index Only Scan 回表次数',1)]:
        v=m[k];lines.append(f"| {label} | {v['baseline_median']*unit:,.3f} | {v['candidate_median']*unit:,.3f} | {v['median_paired_delta']*unit:+,.3f} |")
    lines+=['',f"两种计划在各自估计基数下的原生选路成本分别为 {costs['baseline']['native_selection_cost']:,.2f} 和 {costs['candidate']['native_selection_cost']:,.2f}。固定物理计划并注入相同真实基数后，成本分别为 {costs['baseline']['true_card_recost']:,.2f} 和 {costs['candidate']['true_card_recost']:,.2f}。真实基数最优计划的成本为 {costs['truth']['true_card_recost']:,.2f}，对应两种选路的 P-error 分别为 {costs['baseline']['p_error']:.4f} 和 {costs['candidate']['p_error']:.4f}。",'']
    lines += [f"根连接的实际行数为 {cards['truth']:,}。原版 PRICE 估计 {cards['baseline']:,.0f} 行，候选估计 {cards['candidate']:,.0f} 行，根连接 Q-error 分别为 {cards['truth']/cards['baseline']:.2f} 和 {cards['truth']/cards['candidate']:.2f}。14 次执行均通过逐节点计划核对，聚合输入行数的运行时观测范围均覆盖真实行数。", ""]
    ix = pairs[1]['candidate']['index_only_details']
    loops = m['index_only_loops']['candidate_median']
    if len(ix)==1:
        launched={r[a]['workers_launched'] for r in pairs[1:] for a in ARMS};workers=', '.join(str(x) for x in sorted(launched));lines+=[f"并行计划每次实际启动的 worker 数为 {workers}。候选计划的 `Index Only Scan` 节点汇总约 {loops:,.0f} 次调用，首个正式轮次每次调用平均输出约 {ix[0]['rows_per_loop']} 行。`Actual Rows` 是四舍五入后的每次调用均值。`Actual Loops` 与 `Heap Fetches` 均取节点汇总值。worker 明细仅用于核验。",'']
    lines+=['共享与临时缓冲计数只取根节点，各并行子节点及 worker 的计数已包含在内。每块 8 KiB。共享缓冲读入可由操作系统缓存满足，命中次数包含反复访问同一缓存块。当前原始记录没有 I/O 耗时字段。临时块数、哈希批次及索引调用数描述了本例的执行差异，单条查询的重复观测无法分解各因素对运行时间的因果影响。','']
    lines += ['[逐次数据及统计](summary.json) · [14 份脱敏 EXPLAIN ANALYZE 实际计划](actual_plans_redacted.jsonl)', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary, raw = analyze(args.observations, args.receipt)
    args.out.mkdir(parents=True, exist_ok=True)
    evidence = "".join(json.dumps(row, allow_nan=False) + "\n" for row in raw).encode("utf-8")
    summary["evidence_sha256"] = sha256(evidence).hexdigest()
    (args.out / summary["evidence_file"]).write_bytes(evidence)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(markdown(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
