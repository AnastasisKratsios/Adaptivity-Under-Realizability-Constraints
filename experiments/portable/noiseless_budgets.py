"""Portable audit, replay, plotting and fresh training for the noiseless sweeps."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import noiseless_task_sweeps as study

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'noiseless_task_sweeps'


def train_job(payload):
    family, method, budget, seed, config = payload
    key = study.key_for(family, method, budget, seed)
    for name in ['models', 'training', 'histories', 'rows', 'per_task', 'examples']:
        (OUT / name).mkdir(parents=True, exist_ok=True)
    done = OUT / 'training' / f'{key}.json'
    checkpoint = OUT / 'models' / f'{key}.pt'
    if done.exists():
        row = study.read(done)
        assert row['checkpoint_sha256'] == study.sha(checkpoint)
        return key
    old_output = study.qb.OUT
    try:
        study.qb.OUT = OUT
        row = study.qb.train_one((family, method, budget, seed, 0.0, config))
    finally:
        study.qb.OUT = old_output
    row['checkpoint_sha256'] = study.sha(checkpoint)
    study.write(done, row)
    return key


def summary(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['family'], row['method'], row['budget']), []).append(row)
    result = []
    for (family, method, budget), rr in sorted(groups.items()):
        rr = sorted(rr, key=lambda r: r['seed'])
        assert [r['seed'] for r in rr] == study.SEEDS
        entry = dict(family=family, method=method, budget=budget,
                     seeds=study.SEEDS, parameters=rr[0]['parameters'])
        for metric in study.qb.METRICS:
            values = [r[f'mean_{metric}'] for r in rr]
            entry[f'mean_{metric}'] = float(study.qb.np.mean(values))
            entry[f'seed_sd_{metric}'] = float(study.qb.np.std(values, ddof=1))
            if metric in ['grid_sup', 'any_moving_hit']:
                entry[f'seed_means_{metric}'] = values
        result.append(entry)
    return result


def collect_fresh():
    rows = []
    for family in study.ALL_FAMILIES:
        for method in study.METHODS:
            for budget in study.BUDGETS:
                for seed in study.SEEDS:
                    key = study.key_for(family, method, budget, seed)
                    row = study.read(OUT / 'training' / f'{key}.json')
                    row.update(reused=False, joint_noise=0.0, test_noise=0.0,
                        pretrain_noise=0.0 if method == 'guided' else None,
                        checkpoint_file=f'{OUT.name}/models/{key}.pt',
                        array_file=f'{OUT.name}/per_task/{row["per_task_file"]}',
                        history_file=f'{OUT.name}/histories/{key}.json')
                    rows.append(row)
    study.write(OUT / 'results.json', rows)
    study.write(OUT / 'summary.json', summary(rows))


def audit():
    rows = study.read(OUT / 'results.json')
    config = study.read(OUT / 'config.json')
    assert len(rows) == 288
    for name, digest in config['source_hashes'].items():
        assert study.sha(ROOT / name) == digest, name
    assert summary(rows) == study.read(OUT / 'summary.json')
    arrays_checked = 0
    for row in rows:
        assert study.sha(ROOT / row['checkpoint_file']) == row['checkpoint_sha256']
        saved = study.qb.torch.load(ROOT / row['checkpoint_file'], map_location='cpu', weights_only=False)
        assert all(saved['config'][k] == config[k] for k in study.MATCH_FIELDS)
        assert saved['noise_std'] == row['joint_noise'] == row['test_noise'] == 0.0
        assert row['pretrain_noise'] == (0.0 if row['method'] == 'guided' else None)
        history = study.read(ROOT / row['history_file'])
        assert [r['step'] for r in history] == list(range(0, 5001, 1000))
        with study.qb.np.load(ROOT / row['array_file']) as arrays:
            for metric in study.qb.METRICS:
                data = arrays[metric]
                assert data.shape == (8, 512) and study.qb.np.isfinite(data).all()
                assert study.qb.np.array_equal(data, study.qb.np.repeat(data[:1], 8, axis=0))
                assert abs(float(data.mean()) - row[f'mean_{metric}']) < 1e-8
                arrays_checked += 1
    result = dict(agents=len(rows), curves=12, curve_points=96,
                  metric_arrays=arrays_checked, summaries_exact=True,
                  source_and_checkpoint_hashes_verified=True,
                  matched_protocol_verified=True, zero_noise_repetitions_identical=True)
    study.write(ROOT / 'verification/noiseless_budget_audit.json', result)
    return result


def replay(quick=False, workers=3):
    rows = study.read(OUT / 'results.json')
    config = study.read(OUT / 'config.json')
    if quick:
        rows = [r for r in rows if r['method'] == 'guided' and r['budget'] == 3 and r['seed'] == 0]
        assert len(rows) == 4
    with ProcessPoolExecutor(max_workers=workers) as pool:
        verified = list(pool.map(study.replay_job, [(r, config) for r in rows]))
    result = dict(agents=len(verified), checkpoints=verified,
                  validation_scores_exact=True, all_test_metric_arrays_bitwise_equal=True)
    name = 'quick' if quick else 'full'
    study.write(ROOT / f'verification/noiseless_budget_replay_{name}.json', result)
    return result


def plot(output=None):
    import noiseless_task_sweeps_report as report
    import matplotlib.pyplot as plt
    report.OUT = Path(output) if output is not None else ROOT / 'generated'
    report.OUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context():
        plt.rcdefaults()
        report.plot(study.read(OUT / 'summary.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['audit', 'replay', 'figures'], required=True)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.mode == 'audit':
        print(study.qb.json.dumps(audit()), flush=True)
    elif args.mode == 'replay':
        result = replay(args.quick, args.workers)
        print(f"Replayed {result['agents']} noiseless agents exactly.", flush=True)
    else:
        plot()
        print('Rebuilt noiseless_query_errors.pdf/.png in generated/.', flush=True)
