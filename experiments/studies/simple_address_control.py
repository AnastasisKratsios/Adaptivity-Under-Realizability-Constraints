"""Matched affine-address control for the original three-query experiment.

Run: python simple_address_control.py --workers 3
The original value and oscillatory-address results are reused, not retrained.
Only family='address_linear' is new; training uses agentic.train_one unchanged.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

import agentic as ag

ROOT = Path(__file__).resolve().parent
METHODS = ('fixed', 'adaptive', 'guided', 'oracle')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(config):
    torch, np = ag.torch, ag.np
    checks = ag.checks(config)
    latent = torch.rand(512, 3, generator=torch.Generator().manual_seed(20261006))
    task = ag.Tasks('address_linear', latent, config['depth'], config['delta'])
    assert torch.equal(task.address, 2/3 + latent[:, 0]/3)
    oracle = ag.Learner('oracle', 'address_linear', config['depth'])
    context = oracle.collect(task.query, task.batch)
    assert task.calls == 3
    assert torch.equal(context[:, 1], latent[:, 0])
    assert torch.equal(context[:, 3], latent[:, 1])
    assert torch.equal(context[:, 4], task.address)
    assert torch.allclose(context[:, 5], task.amplitude, atol=1e-6)
    checks['linear_observation_identities'] = True

    # A hidden bit cannot enter context unless a query intersects the moving hat.
    fixed = ag.Learner('fixed', 'address_linear', config['depth'])
    with torch.no_grad():
        fixed.locations.copy_(torch.tensor([.25, .5]))
    z0, z1 = latent.clone(), latent.clone()
    z0[:, 2], z1[:, 2] = 0., 1.
    t0 = ag.Tasks('address_linear', z0, config['depth'], config['delta'])
    t1 = ag.Tasks('address_linear', z1, config['depth'], config['delta'])
    assert torch.equal(fixed.collect(t0.query, len(z0)), fixed.collect(t1.query, len(z1)))
    checks['linear_hidden_bit_nonleakage'] = True

    # Both maps preserve the uniform address marginal; numerical sanity check.
    s = (torch.arange(8192) + .5) / 8192
    for name, address in [('linear', 2/3+s/3),
                          ('oscillatory', 2/3+ag.tent(ag.tent(s, 1), 4)/3)]:
        counts = torch.histc(address, bins=16, min=2/3, max=1.)
        assert torch.equal(counts, torch.full((16,), 512.))
        checks[name + '_address_bin_counts'] = counts.tolist()

    # Adding a task family must not change evaluation of saved original models.
    comparisons = {}
    for family, method in [('value', 'guided'), ('address', 'guided'), ('address', 'oracle')]:
        key = f'{family}_{method}_seed0'
        saved = torch.load(ROOT/'results'/'models'/f'{key}.pt', weights_only=False)
        model = ag.Learner(method, family, saved['config']['depth'])
        model.load_state_dict(saved['state_dict'])
        _, _, arrays = ag.evaluate(model, family, latent, saved['config'])
        reference = np.load(ROOT/'results'/'per_task'/f'{key}.npz')
        for metric, values in arrays.items():
            assert np.array_equal(values, reference[metric]), (key, metric)
        comparisons[key] = 'all per-task metrics bitwise identical'
    checks['original_checkpoint_regression'] = comparisons
    return checks


def train_seed(payload):
    seed, config, output, methods = payload
    out = Path(output)
    rows = []
    for method in methods:
        row_path = out/'rows'/f'address_linear_{method}_seed{seed}.json'
        if row_path.exists():
            row = json.loads(row_path.read_text())
        else:
            row = ag.train_one(method, 'address_linear', seed, config, out)
            ag.write_json(row_path, row)
        print(f"DONE seed={seed} {method}: error={row['mean_grid_sup']:.6f} "
              f"hit={row['mean_q3_moving_hit']:.2%}", flush=True)
        rows.append(row)
    return rows


def summarize(out):
    new = [json.loads(p.read_text()) for p in sorted((out/'rows').glob('*.json'))]
    old = json.loads((ROOT/'results'/'results.json').read_text())
    all_rows = old + new
    ag.write_json(out/'results.json', new)
    ag.write_json(out/'comparison_results.json', all_rows)
    summary = []
    for family in ('value', 'address_linear', 'address'):
        for method in METHODS:
            group = [r for r in all_rows if r['family'] == family and r['method'] == method]
            if not group:
                continue
            row = {'family': family, 'method': method, 'seeds': [r['seed'] for r in group],
                   'source': 'new control' if family == 'address_linear' else 'original pilot'}
            for metric in ('grid_sup', 'q3_moving_hit', 'any_moving_hit', 'q3_address_error'):
                values = [r['mean_'+metric] for r in group]
                row['mean_'+metric] = float(ag.np.mean(values))
                row['seed_sd_'+metric] = float(ag.np.std(values, ddof=1)) if len(values)>1 else 0.
                row['seed_means_'+metric] = values
            summary.append(row)
    ag.write_json(out/'summary.json', summary)
    with (out/'results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(new[0]))
        writer.writeheader()
        writer.writerows(new)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'simple_address_control')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for folder in ('models', 'histories', 'examples', 'per_task', 'rows'):
        (out/folder).mkdir(exist_ok=True)
    config = json.loads((ROOT/'results'/'config.json').read_text())
    config.update(families=['address_linear'], query_noise_start=0.,
                  address_rule='a = 2/3 + s1/3', reference_directory='results',
                  observation_noise=0., study_version=1)
    if args.summarize_only:
        summarize(out)
        return
    if (out/'config.json').exists():
        assert json.loads((out/'config.json').read_text()) == config, 'Existing config differs'
    ag.write_json(out/'config.json', config)
    ag.write_json(out/'checks.json', verify(config))
    ag.write_json(out/'provenance.json', {
        'description': 'Same train_one, settings, task streams and architecture as original pilot; affine address only.',
        'sha256': {str(p.relative_to(ROOT)): digest(p) for p in
                   [ROOT/'agentic.py', Path(__file__), ROOT/'results'/'results.json',
                    ROOT/'results'/'config.json']}})
    print('Interaction, address marginal, and original-checkpoint checks passed.', flush=True)
    if args.verify_only:
        return
    jobs = [(seed, config, str(out), METHODS) for seed in config['seeds']]
    if args.workers == 1:
        for job in jobs:
            train_seed(job)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            list(pool.map(train_seed, jobs))
    summary = summarize(out)
    for row in summary:
        print(row['family'], row['method'], round(row['mean_grid_sup'], 6),
              round(row['mean_q3_moving_hit'], 6), flush=True)


if __name__ == '__main__':
    main()
