"""Matched identity-value control: replace g_4(s) by s, leaving training unchanged.

Run: python simple_value_control.py --workers 3
Existing value/address results and the affine-address control are read only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import agentic as ag
from simple_address_control import METHODS, digest, verify as verify_previous

ROOT = Path(__file__).resolve().parent


def verify(config):
    checks = verify_previous(config)
    torch, np = ag.torch, ag.np
    latent = torch.rand(512, 3, generator=torch.Generator().manual_seed(20261006))
    simple = ag.Tasks('value_linear', latent, config['depth'], config['delta'])
    original = ag.Tasks('value', latent, config['depth'], config['delta'])
    assert torch.equal(simple.address, original.address)
    assert torch.equal(simple.c0, original.c0) and torch.equal(simple.c1, original.c1)
    assert torch.equal(simple.amplitude, latent[:, 1])
    prescribed = ag.Learner('oracle', 'value_linear', config['depth'])
    context = prescribed.collect(simple.query, simple.batch)
    assert simple.calls == 3
    assert torch.equal(context[:, 1], simple.address)
    assert torch.equal(context[:, 3], simple.amplitude)
    assert torch.equal(context[:, 4], simple.address)
    assert torch.allclose(context[:, 5], simple.amplitude, atol=1e-6)
    checks['simple_value_observation_identities'] = True
    checks['address_and_static_coefficients_unchanged'] = True

    # Neither value variant changes the marginal moving-hat height distribution.
    s = (torch.arange(8192)+.5)/8192
    for name, amplitude in [('linear', s), ('oscillatory', ag.tent(s, 4))]:
        counts = torch.histc(amplitude, bins=16, min=0., max=1.)
        assert torch.equal(counts, torch.full((16,), 512.))
        checks[name+'_amplitude_bin_counts'] = counts.tolist()

    # The first two observations alone identify the simple-value task.
    fixed = ag.Learner('fixed', 'value_linear', config['depth'])
    task = ag.Tasks('value_linear', latent, config['depth'], config['delta'])
    c = fixed.collect(task.query, task.batch)
    x = ag.evaluation_points(task)
    a, s = c[:, 1, None], c[:, 3, None]
    analytic = a*ag.hat(x, 0., config['delta']) + s*ag.hat(x, .25, config['delta'])
    analytic += s*ag.hat(x, a, config['delta'])
    assert torch.equal(analytic, task.values(x))
    checks['simple_value_identified_by_first_two_fixed_observations'] = True

    comparisons = {}
    for method in METHODS:
        key = f'address_linear_{method}_seed0'
        path = ROOT/'simple_address_control'
        saved = torch.load(path/'models'/f'{key}.pt', weights_only=False)
        model = ag.Learner(method, 'address_linear', config['depth'])
        model.load_state_dict(saved['state_dict'])
        _, _, arrays = ag.evaluate(model, 'address_linear', latent, saved['config'])
        ref = np.load(path/'per_task'/f'{key}.npz')
        for metric, values in arrays.items():
            assert np.array_equal(values, ref[metric]), (key, metric)
        comparisons[key] = 'all per-task metrics bitwise identical'
    checks['address_control_checkpoint_regression'] = comparisons
    return checks


def train_seed(payload):
    seed, config, output = payload
    out = Path(output)
    for method in METHODS:
        row_path = out/'rows'/f'value_linear_{method}_seed{seed}.json'
        if row_path.exists():
            row = json.loads(row_path.read_text())
        else:
            row = ag.train_one(method, 'value_linear', seed, config, out)
            ag.write_json(row_path, row)
        print(f"DONE seed={seed} {method}: error={row['mean_grid_sup']:.6f} "
              f"hit={row['mean_q3_moving_hit']:.2%}", flush=True)


def summarize(out):
    new = [json.loads(p.read_text()) for p in sorted((out/'rows').glob('*.json'))]
    old = json.loads((ROOT/'results'/'results.json').read_text())
    address = json.loads((ROOT/'simple_address_control'/'results.json').read_text())
    rows = old+address+new
    ag.write_json(out/'results.json', new)
    ag.write_json(out/'comparison_results.json', rows)
    summary = []
    for family in ('value_linear', 'value', 'address_linear', 'address'):
        for method in METHODS:
            group = sorted([r for r in rows if r['family']==family and r['method']==method],
                           key=lambda r:r['seed'])
            if not group:
                continue
            row = {'family':family, 'method':method, 'seeds':[r['seed'] for r in group],
                   'source':{'value_linear':'new simple-value control',
                             'address_linear':'earlier simple-address control'}.get(family,'original pilot')}
            for metric in ('grid_sup','q3_moving_hit','any_moving_hit','q3_address_error'):
                values = [r['mean_'+metric] for r in group]
                row['mean_'+metric] = float(ag.np.mean(values))
                row['seed_sd_'+metric] = float(ag.np.std(values,ddof=1)) if len(values)>1 else 0.
                row['seed_means_'+metric] = values
            summary.append(row)
    ag.write_json(out/'summary.json',summary)
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(new[0]))
        writer.writeheader(); writer.writerows(new)
    return summary


def audit(out, config):
    rows=json.loads((out/'results.json').read_text())
    assert len(rows)==12 and len({(r['method'],r['seed']) for r in rows})==12
    latent=ag.torch.rand(512,3,generator=ag.torch.Generator().manual_seed(20261006))
    checked=[]
    for row in rows:
        key=f"value_linear_{row['method']}_seed{row['seed']}"
        saved=ag.torch.load(out/'models'/f'{key}.pt',weights_only=False)
        assert saved['config']==config and saved['family']=='value_linear'
        model=ag.Learner(row['method'],'value_linear',config['depth'])
        model.load_state_dict(saved['state_dict'])
        metrics,_,arrays=ag.evaluate(model,'value_linear',latent,config)
        ref=ag.np.load(out/'per_task'/f'{key}.npz')
        for metric,values in arrays.items():
            assert values.shape==(512,) and ag.np.isfinite(values).all()
            assert ag.np.array_equal(values,ref[metric]),(key,metric)
        for metric,value in metrics.items():
            assert value==row[metric],(key,metric)
        history=json.loads((out/'histories'/f'{key}.json').read_text())
        assert [h['step'] for h in history]==[0,1000,2000,3000,4000,5000]
        assert min(history,key=lambda h:h['mean_grid_sup'])['step']==row['best_step']
        assert sum(p.numel() for p in model.parameters())==row['parameters']
        checked.append({'key':key,'all_metrics_bitwise_equal':True,'selected_step':row['best_step']})
    result={'models_checked':len(checked),'per_task_arrays_checked':len(checked)*len(arrays),
            'selected_checkpoint_verified':True,'checks':checked}
    ag.write_json(out/'audit.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'simple_value_control')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--summarize-only',action='store_true')
    parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args()
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    for folder in ('models','histories','examples','per_task','rows'):
        (out/folder).mkdir(exist_ok=True)
    config=json.loads((ROOT/'results'/'config.json').read_text())
    config.update(families=['value_linear'],query_noise_start=0.,value_rule='v(s) = s',
                  reference_directory='results',observation_noise=0.,study_version=1)
    if args.summarize_only:
        summarize(out); return
    if args.audit_only:
        audit(out,config); print('Saved-model audit passed.'); return
    if (out/'config.json').exists():
        assert json.loads((out/'config.json').read_text())==config,'Existing config differs'
    ag.write_json(out/'config.json',config)
    ag.write_json(out/'checks.json',verify(config))
    ag.write_json(out/'provenance.json',{
        'description':'Same train_one, settings, seeds, and architecture; replace g_4(s) by s only.',
        'sha256':{str(p.relative_to(ROOT)):digest(p) for p in
                  [ROOT/'agentic.py',Path(__file__),ROOT/'simple_address_control.py',
                   ROOT/'results'/'config.json',ROOT/'results'/'results.json',
                   ROOT/'simple_address_control'/'results.json']}})
    print('Value identities, marginal distributions, and prior-checkpoint checks passed.',flush=True)
    if args.verify_only:
        return
    jobs=[(seed,config,str(out)) for seed in config['seeds']]
    if args.workers==1:
        for job in jobs:
            train_seed(job)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers,len(jobs))) as pool:
            list(pool.map(train_seed,jobs))
    summary=summarize(out)
    audit(out,config)
    for row in summary:
        print(row['family'],row['method'],round(row['mean_grid_sup'],6),
              round(row['mean_q3_moving_hit'],6),flush=True)


if __name__=='__main__':
    main()
