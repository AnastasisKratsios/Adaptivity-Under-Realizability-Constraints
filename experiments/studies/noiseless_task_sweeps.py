"""Add matched identity-map controls to the existing clean query-budget study.

The original training/evaluation functions are called without modification.
Run --mode check, --mode run --workers 8, --mode audit, then --mode replay.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import time

import query_budget as qb

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'noiseless_task_sweeps'
SOURCE = ROOT / 'training_noise_study'
BUDGETS = [3, 4, 5, 6, 8, 10, 12, 14]
SEEDS = [0, 1, 2]
NEW_FAMILIES = ['value_linear', 'address_linear']
ALL_FAMILIES = ['value_linear', 'value', 'address_linear', 'address']
METHODS = ['grid', 'adaptive', 'guided']
MATCH_FIELDS = ['depth', 'delta', 'steps', 'batch_tasks', 'validation_tasks',
                'test_tasks', 'validate_every', 'decoder_warmup_steps',
                'query_pretrain_steps', 'repeats', 'max_queries', 'fixed_history_slots']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key_for(family, method, budget, seed):
    return f'{family}_{method}_n{budget}_seed{seed}_noise0'


def configuration():
    config = read(ROOT / 'query_budget_extended/config.json')
    for name in ['matched_repetition_controls', 'completed_main_models',
                 'completed_matched_repetition_models', 'frozen_measurements',
                 'reused_frozen_measurements']:
        config.pop(name, None)
    config.update(study='noiseless_task_sweeps', version=1,
                  families=NEW_FAMILIES, methods=METHODS, budgets=BUDGETS,
                  seeds=SEEDS, noise_levels=[0.0],
                  source_hashes={name: sha(ROOT / name) for name in
                                 ['agentic.py', 'noise_study.py', 'query_budget.py',
                                  'noiseless_task_sweeps.py']},
                  reused_families=['value', 'address'],
                  protocol='Original query_budget.train_one with zero noise in guidance, joint training, validation and testing.',
                  fixed_baseline='Predetermined grid, not Experiment 1 learned global locations.',
                  seed_policy='All three seeds retained, with no restarts selected by performance.')
    return config


def prepare(folder, config):
    folder = Path(folder)
    for name in ['models', 'training', 'histories', 'rows', 'per_task', 'examples', 'checks']:
        (folder / name).mkdir(parents=True, exist_ok=True)
    if (folder / 'config.json').exists():
        assert read(folder / 'config.json') == config, 'Frozen study configuration changed.'
    else:
        write(folder / 'config.json', config)


def train_job(job):
    family, method, budget, seed, config = job
    qb.OUT = OUT
    key = key_for(family, method, budget, seed)
    checkpoint = OUT / 'models' / f'{key}.pt'
    done = OUT / 'training' / f'{key}.json'
    if done.exists():
        row = read(done)
        assert row['checkpoint_sha256'] == sha(checkpoint)
        return dict(key=key, cached=True, error=row['mean_grid_sup'])
    row = qb.train_one((family, method, budget, seed, 0.0, config))
    row['checkpoint_sha256'] = sha(checkpoint)
    write(done, row)
    return dict(key=key, cached=False, error=row['mean_grid_sup'], seconds=row['training_seconds'])


def legacy_rows():
    return [row for row in read(SOURCE / 'results.json')
            if row['family'] in ['value', 'address'] and row['method'] in METHODS
            and row['budget'] in BUDGETS and row['seed'] in SEEDS
            and row['joint_noise'] == 0 and row['test_noise'] == 0
            and row['pretrain_noise'] in [None, 0]]


def combined_rows():
    rows = []
    for row in legacy_rows():
        data = dict(row)
        data.update(reused=True,
                    checkpoint_file=row['checkpoint'],
                    array_file=(SOURCE / 'per_task' / row['per_task_file']).relative_to(ROOT).as_posix(),
                    history_file=f"query_budget_extended/histories/{key_for(row['family'],row['method'],row['budget'],row['seed'])}.json")
        rows.append(data)
    for path in sorted((OUT / 'training').glob('*.json')):
        row = read(path)
        data = dict(row)
        key = key_for(row['family'], row['method'], row['budget'], row['seed'])
        data.update(reused=False, joint_noise=0.0, test_noise=0.0,
                    pretrain_noise=0.0 if row['method'] == 'guided' else None,
                    checkpoint_file=f'{OUT.name}/models/{key}.pt',
                    array_file=f'{OUT.name}/per_task/{row["per_task_file"]}',
                    history_file=f'{OUT.name}/histories/{key}.json')
        rows.append(data)
    return rows


def summarize():
    rows = combined_rows()
    groups = {}
    for row in rows:
        groups.setdefault((row['family'], row['method'], row['budget']), []).append(row)
    summary = []
    for (family, method, budget), rr in sorted(groups.items()):
        rr = sorted(rr, key=lambda r: r['seed'])
        assert len({r['seed'] for r in rr}) == len(rr)
        entry = dict(family=family, method=method, budget=budget,
                     seeds=[r['seed'] for r in rr], parameters=rr[0]['parameters'])
        for metric in qb.METRICS:
            values = [r[f'mean_{metric}'] for r in rr]
            entry[f'mean_{metric}'] = float(qb.np.mean(values))
            entry[f'seed_sd_{metric}'] = float(qb.np.std(values, ddof=1)) if len(values)>1 else 0.0
            if metric in ['grid_sup', 'any_moving_hit']:
                entry[f'seed_means_{metric}'] = values
        summary.append(entry)
    write(OUT / 'results.json', rows)
    write(OUT / 'summary.json', summary)
    return rows, summary


def check(config):
    checks = {}
    latent, normal = qb.data(16, 1)
    for family in NEW_FAMILIES:
        task = qb.Tasks(family, latent, config['depth'], config['delta'])
        if family == 'value_linear':
            assert qb.torch.equal(task.amplitude, latent[:, 1])
        else:
            assert qb.torch.equal(task.address, 2/3 + latent[:, 0]/3)
        for method in METHODS:
            counts = []
            for budget in BUDGETS:
                model = qb.BudgetLearner(method, budget)
                counts.append(sum(p.numel() for p in model.parameters()))
                task = qb.Tasks(family, latent, config['depth'], config['delta'])
                access = qb.NoisyAccess(task, qb.torch.zeros(16, budget))
                context = model.collect(access, 16)
                assert task.calls == budget and context.shape == (16, budget, 2)
                assert qb.torch.equal(context[:, :, 1], task.values(context[:, :, 0]))
            assert len(set(counts)) == 1
            checks[f'{family}_{method}_parameters'] = counts[0]
    old = read(ROOT / 'query_budget_extended/config.json')
    assert all(config[k] == old[k] for k in MATCH_FIELDS)
    assert len(legacy_rows()) == 144
    # One full reference retraining verifies the wrapper preserves the old protocol.
    ref = OUT / 'checks/reference_retraining'
    prepare(ref, config)
    qb.OUT = ref
    key = key_for('value', 'guided', 3, 0)
    if not (ref / 'models' / f'{key}.pt').exists():
        qb.train_one(('value', 'guided', 3, 0, 0.0, config))
    actual = qb.torch.load(ref / 'models' / f'{key}.pt', map_location='cpu', weights_only=False)
    expected = qb.torch.load(ROOT / 'query_budget_extended/models' / f'{key}.pt',
                             map_location='cpu', weights_only=False)
    assert all(qb.torch.equal(value, expected['state_dict'][name])
               for name, value in actual['state_dict'].items())
    checks.update(original_training_reproduced_bitwise=True,
                  matched_protocol_fields=MATCH_FIELDS, new_runs=144, reused_runs=144,
                  zero_noise_observations_verified=True, all_call_budgets_verified=True)
    write(OUT / 'checks/protocol.json', checks)
    print(json.dumps(checks), flush=True)


def run(config, workers):
    assert read(OUT / 'checks/protocol.json')['original_training_reproduced_bitwise']
    jobs = [(family, method, n, seed, config) for n in BUDGETS
            for method in METHODS for family in NEW_FAMILIES for seed in SEEDS]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(train_job, job): job for job in jobs}
        for completed, future in enumerate(as_completed(futures), 1):
            result = future.result()
            status = dict(completed=completed, total=len(jobs), last=result,
                          elapsed_seconds=time.perf_counter()-started,
                          updated_utc=datetime.now(timezone.utc).isoformat())
            write(OUT / 'progress.json', status)
            print(f'{completed}/{len(jobs)} {result["key"]}: error={result["error"]:.4f}', flush=True)
    rows, summary = summarize()
    assert len(rows) == 288 and len(summary) == 96
    print('Complete: 144 new + 144 reused agents; 96 three-seed curve points.', flush=True)


def audit(config):
    rows, summary = summarize()
    assert len(rows) == 288 and len(summary) == 96
    for name, digest in config['source_hashes'].items():
        assert sha(ROOT / name) == digest
    arrays_checked = 0
    for row in rows:
        assert sha(ROOT / row['checkpoint_file']) == row['checkpoint_sha256']
        saved = qb.torch.load(ROOT / row['checkpoint_file'], map_location='cpu', weights_only=False)
        assert all(saved['config'][k] == config[k] for k in MATCH_FIELDS)
        assert saved['noise_std'] == 0.0
        assert len(read(ROOT / row['history_file'])) == 6
        with qb.np.load(ROOT / row['array_file']) as arrays:
            for metric in qb.METRICS:
                data = arrays[metric]
                assert data.shape == (8, 512) and qb.np.isfinite(data).all()
                assert qb.np.array_equal(data, qb.np.repeat(data[:1], 8, axis=0))
                assert abs(float(data.mean()) - row[f'mean_{metric}']) < 1e-8
                arrays_checked += 1
    assert all(r['seeds'] == [0,1,2] for r in summary)
    result = dict(agents=288, new_agents=144, reused_agents=144, metric_arrays=arrays_checked,
                  curves=12, curve_points=96, source_hashes_verified=True,
                  matched_protocol_verified=True, zero_noise_repetitions_identical=True)
    write(OUT / 'checks/audit.json', result)
    print(json.dumps(result), flush=True)


def replay_job(job):
    row, config = job
    saved = qb.torch.load(ROOT / row['checkpoint_file'], map_location='cpu', weights_only=False)
    model = qb.BudgetLearner(row['method'], row['budget'])
    model.load_state_dict(saved['state_dict'])
    latent, noise = qb.data(config['test_tasks'], config['repeats'])
    _, arrays, _ = qb.evaluate(model, row['family'], config, 0.0, latent, noise)
    with qb.np.load(ROOT / row['array_file']) as original:
        assert all(qb.np.array_equal(arrays[k], original[k]) for k in qb.METRICS)
    latent, noise = qb.data(config['validation_tasks'], 4, True)
    metrics, _, _ = qb.evaluate(model, row['family'], config, 0.0, latent, noise, ngrid=129)
    best = min(r['mean_grid_sup'] for r in read(ROOT / row['history_file']))
    assert metrics['mean_grid_sup'] == best
    return row['checkpoint_file']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=['check','run','summarize','audit','replay'])
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    config = configuration()
    prepare(OUT, config)
    if args.mode == 'check': check(config)
    elif args.mode == 'run': run(config, args.workers)
    elif args.mode == 'summarize':
        rows, summary = summarize()
        print(f'{len(rows)} agents, {len(summary)} groups')
    elif args.mode == 'audit': audit(config)
    else:
        rows = combined_rows()
        assert len(rows) == 288
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            verified = list(executor.map(replay_job, [(r,config) for r in rows]))
        result = dict(agents=len(verified), validation_scores_exact=True,
                      all_test_metric_arrays_bitwise_equal=True, checkpoints=verified)
        write(OUT / 'checks/checkpoint_replay.json', result)
        print(f'Exact validation and test replay passed for all {len(verified)} agents.', flush=True)


if __name__ == '__main__':
    main()
