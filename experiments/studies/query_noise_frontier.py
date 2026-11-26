"""Dense, frozen-policy noise frontiers for the existing 14-slot value agents.

python query_noise_frontier.py --mode evaluate --workers 3
python query_noise_frontier.py --mode summarize
python query_noise_frontier.py --mode plot

No training or checkpoint selection occurs here. Both training stages used
noise SD 0.08. Each budget uses its previously selected checkpoint at all test
levels. Existing test measurements are reused after a checkpoint regression
check; new measurements only refine the test-noise grid.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import time

import training_noise as tn

ROOT = tn.ROOT
OUT = ROOT/'query_noise_frontier'
np, torch = tn.np, tn.torch
BUDGETS = [3, 4, 5, 6, 8, 10, 12, 14]
NOISE = sorted(set([round(i*.005, 3) for i in range(41)] + [.001, .0025]))
THRESHOLDS = [.10, .15, .20, .25]
TRAIN_NOISE = .08


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def setup():
    training_config = read(tn.OUT/'config.json')
    config = dict(version=1, family='value', method='guided', budgets=BUDGETS,
                  seeds=[0, 1, 2], pretrain_noise=TRAIN_NOISE, joint_noise=TRAIN_NOISE,
                  test_noise_levels=NOISE, error_thresholds=THRESHOLDS,
                  tasks=512, repeats=8, ngrid=257,
                  training_config=training_config,
                  note='Frozen existing checkpoints; no selection across training regimes.',
                  evaluation_source_hashes={name:tn.sha256(ROOT/name) for name in
                                           ['agentic.py','noise_study.py','query_budget.py']})
    for name in ['rows','per_task','checks']:
        (OUT/name).mkdir(parents=True,exist_ok=True)
    if (OUT/'config.json').exists():
        assert read(OUT/'config.json') == config, 'Protocol changed: use a new output directory.'
    else:
        tn.write_json(OUT/'config.json',config)
    specs=[s for s in tn.specifications(training_config) if
           s['family']=='value' and s['method']=='guided' and
           s['pretrain_noise']==TRAIN_NOISE and s['joint_noise']==TRAIN_NOISE]
    assert len(specs)==24
    return config,specs


def evaluate_one(job):
    spec, config=job
    key=tn.model_key(spec)
    start=time.perf_counter()
    model,saved=tn.load_model(spec)
    assert sum(p.numel() for p in model.parameters())==13666
    assert saved['config']['max_queries']==14
    digest=tn.sha256(ROOT/spec['checkpoint'])
    latent,standard=tn.data(config['tasks'],config['repeats'])

    # Re-evaluate one original condition before reusing or extending a model.
    reference_key=f'{key}_test{tn.level_key(TRAIN_NOISE)}'
    ref_row=read(tn.OUT/'rows'/f'{reference_key}.json')
    assert ref_row['checkpoint_sha256']==digest
    means,arrays,_=tn.evaluate(model,'value',config['training_config'],TRAIN_NOISE,
                               latent,standard)
    ref=np.load(tn.OUT/'per_task'/ref_row['per_task_file'])
    for metric,values in arrays.items():
        assert np.array_equal(values,ref[metric]),(key,metric)
    for metric,value in means.items():
        assert value==ref_row[metric],(key,metric)
    tn.write_json(OUT/'checks'/f'{key}.json',dict(checkpoint=spec['checkpoint'],
                   checkpoint_sha256=digest,original_metrics_bitwise_identical=True,
                   original_metric_arrays_checked=len(arrays)))

    new_count,reused_count,cached=0,0,0
    for level in NOISE:
        row_key=f'{key}_test{tn.level_key(level)}'
        row_path=OUT/'rows'/f'{row_key}.json'
        if row_path.exists():
            row=read(row_path)
            assert row['checkpoint_sha256']==digest and row['test_noise']==level
            assert (OUT/'per_task'/row['per_task_file']).exists()
            cached+=1
            continue
        old_path=tn.OUT/'rows'/f'{row_key}.json'
        if old_path.exists() and (tn.OUT/'per_task'/f'{row_key}.npz').exists():
            previous=read(old_path)
            assert previous['checkpoint_sha256']==digest
            old_arrays=np.load(tn.OUT/'per_task'/previous['per_task_file'])
            arrays={m:old_arrays[m] for m in ['grid_sup','any_moving_hit']}
            means={k:v for k,v in previous.items() if k.startswith('mean_')}
            origin='reused test measurement'
            reused_count+=1
        else:
            means,arrays,_=tn.evaluate(model,'value',config['training_config'],level,
                                       latent,standard)
            origin='new test measurement'
            new_count+=1
        np.savez_compressed(OUT/'per_task'/f'{row_key}.npz',
                            grid_sup=arrays['grid_sup'],any_moving_hit=arrays['any_moving_hit'])
        row=dict(**spec,test_noise=level,checkpoint_sha256=digest,
                 parameters=13666,tasks=config['tasks'],repeats=config['repeats'],
                 origin=origin,per_task_file=f'{row_key}.npz',**means)
        tn.write_json(row_path,row)
    return dict(model=key,new=new_count,reused=reused_count,cached=cached,
                seconds=round(time.perf_counter()-start,1))


def crossing(levels, errors, threshold):
    """First crossing: all lower noise levels must also meet the threshold.

    Linear interpolation is only along noise, never a fit across query budgets.
    Below-floor and above-range cases are explicit, not extrapolated.
    """
    if errors[0] > threshold:
        return dict(status='not_reached_at_zero',noise=None,lower=None,upper=None)
    above=np.flatnonzero(np.asarray(errors)>threshold)
    if not len(above):
        return dict(status='right_censored',noise=float(levels[-1]),
                    lower=float(levels[-1]),upper=None)
    j=int(above[0])
    lo,hi=float(levels[j-1]),float(levels[j])
    a,b=float(errors[j-1]),float(errors[j])
    result=lo+(threshold-a)*(hi-lo)/(b-a)
    assert lo-1e-12<=result<=hi+1e-12 and a<=threshold<b
    assert np.all(np.asarray(errors[:j])<=threshold)
    return dict(status='bracketed',noise=float(result),lower=lo,upper=hi,
                lower_error=a,upper_error=b)


def fit_power(points, min_budget):
    chosen=[r for r in points if r['budget']>=min_budget and
            r['status']=='bracketed' and r['noise']>0]
    if len(chosen)<3:
        return dict(points=len(chosen),exponent=None)
    x=np.log([r['budget'] for r in chosen]); y=np.log([r['noise'] for r in chosen])
    slope,intercept=np.polyfit(x,y,1)
    residual=y-(intercept+slope*x)
    r2=1-float(residual@residual)/float(((y-y.mean())**2).sum())
    return dict(points=len(chosen),budgets=[r['budget'] for r in chosen],
                exponent=float(slope),coefficient=float(np.exp(intercept)),r_squared=r2)


def summarize():
    config=read(OUT/'config.json')
    rows=sorted([read(p) for p in (OUT/'rows').glob('*.json')],
                key=lambda r:(r['budget'],r['seed'],r['test_noise']))
    assert len(rows)==24*len(NOISE)
    index={(r['budget'],r['seed'],r['test_noise']):r for r in rows}
    assert len(index)==len(rows)
    summary=[]; curves={}; array_count=0
    for n in BUDGETS:
        seed_curves=[]
        for seed in [0,1,2]:
            values=[]
            for eta in NOISE:
                row=index[n,seed,eta]
                arrays=np.load(OUT/'per_task'/row['per_task_file'])
                for metric in ['grid_sup','any_moving_hit']:
                    arr=arrays[metric]
                    assert arr.shape==(8,512) and np.isfinite(arr).all()
                    assert float(arr.mean())==row['mean_'+metric]
                    if eta==0:
                        assert np.array_equal(arr,np.broadcast_to(arr[0],arr.shape))
                    array_count+=1
                values.append(row['mean_grid_sup'])
            seed_curves.append(values)
        curves[n]=np.asarray(seed_curves)
        for j,eta in enumerate(NOISE):
            values=curves[n][:,j]
            summary.append(dict(budget=n,test_noise=eta,mean_grid_sup=float(values.mean()),
                                seed_sd_grid_sup=float(values.std(ddof=1)),
                                seed_means_grid_sup=values.tolist()))
    frontiers=[]
    for eps in THRESHOLDS:
        for n in BUDGETS:
            for seed in ['mean',0,1,2]:
                values=curves[n].mean(0) if seed=='mean' else curves[n][seed]
                row=dict(error_threshold=eps,budget=n,seed=seed,
                         clean_error=float(values[0]),**crossing(NOISE,values,eps))
                frontiers.append(row)
    requirements=[]
    for eps in THRESHOLDS:
        for j,eta in enumerate(NOISE):
            feasible=[n for n in BUDGETS if max(curves[n].mean(0)[:j+1])<=eps]
            requirements.append(dict(error_threshold=eps,test_noise=eta,
                                     minimum_tested_budget=min(feasible) if feasible else None,
                                     status='attained' if feasible else 'not_attained_up_to_14'))
    fits=[]
    for eps in THRESHOLDS:
        points=[r for r in frontiers if r['error_threshold']==eps and r['seed']=='mean']
        fits.append(dict(error_threshold=eps,
                         all_bracketed=fit_power(points,3),
                         common_budgets_8_to_14=fit_power(points,8),
                         note='Descriptive log-log fit eta_max = c*N^alpha; no extrapolation.'))
    tn.write_json(OUT/'results.json',rows)
    tn.write_json(OUT/'summary.json',summary)
    tn.write_json(OUT/'frontiers.json',frontiers)
    tn.write_json(OUT/'query_requirements.json',requirements)
    tn.write_json(OUT/'scaling_diagnostics.json',fits)
    for name,data in [('summary',summary),('frontiers',frontiers),('query_requirements',requirements)]:
        fields=list(dict.fromkeys(k for r in data for k in r))
        with (OUT/f'{name}.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader();writer.writerows(data)
    checks=[read(p) for p in (OUT/'checks').glob('*.json')]
    assert len(checks)==24 and all(c['original_metrics_bitwise_identical'] for c in checks)
    for check in checks:
        assert tn.sha256(ROOT/check['checkpoint'])==check['checkpoint_sha256']
    audit=dict(models=24,training_runs=0,measurements=len(rows),noise_levels=len(NOISE),
               new_measurements=sum(r['origin']=='new test measurement' for r in rows),
               reused_measurements=sum(r['origin']=='reused test measurement' for r in rows),
               saved_metric_arrays_checked=array_count,
               original_arrays_bitwise_verified=sum(c['original_metric_arrays_checked'] for c in checks),
               checkpoints_unchanged=True,selection_across_training_regimes=False,
               bracketed_mean_frontiers=sum(r['seed']=='mean' and r['status']=='bracketed' for r in frontiers))
    tn.write_json(OUT/'audit.json',audit)
    print(json.dumps(audit),flush=True)


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=read(OUT/'frontiers.json')
    requirements=read(OUT/'query_requirements.json')
    colors=['#147D86','#4267A7','#C47716','#8556A5']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42})
    fig,ax=plt.subplots(figsize=(7.25,4.1))
    for eps,color in zip(THRESHOLDS,colors):
        for seed in [0,1,2]:
            group=[r for r in rows if r['error_threshold']==eps and r['seed']==seed and r['status']=='bracketed']
            ax.plot([r['noise'] for r in group],[r['budget'] for r in group],
                    color=color,alpha=.18,lw=1)
        group=[r for r in rows if r['error_threshold']==eps and r['seed']=='mean' and r['status']=='bracketed']
        ax.plot([r['noise'] for r in group],[r['budget'] for r in group],
                color=color,lw=2.1,marker='o',ms=4.5,mec=color,mfc='white',
                label=rf'$\varepsilon={eps:.2f}$')
    ax.axvline(TRAIN_NOISE,color='#969EA4',lw=1,ls='--',zorder=0)
    ax.set_xlim(0,.185);ax.set_ylim(3,14.7)
    ax.set_xticks(np.arange(0,.181,.02));ax.set_yticks(BUDGETS)
    ax.set_xlabel(r'Observation noise standard deviation $\eta$')
    ax.set_ylabel(r'Query budget $N$')
    ax.grid(alpha=.17)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,title='Mean reconstruction-error threshold',
               loc='upper center',bbox_to_anchor=(.54,1.01),ncol=4,frameon=False,
               fontsize=9,title_fontsize=9)
    fig.tight_layout(rect=(0,0,1,.89))
    fig.savefig(OUT/'noise_query_frontiers.pdf',bbox_inches='tight')
    fig.savefig(OUT/'noise_query_frontiers.png',dpi=190,bbox_inches='tight')
    plt.close(fig)

    # Companion plot shows actual minimum tested budgets at the measured noise
    # levels. It does not suggest that fractional query counts were trained.
    fig,ax=plt.subplots(figsize=(7.25,4.1))
    for eps,color in zip(THRESHOLDS,colors):
        group=[r for r in requirements if r['error_threshold']==eps]
        values=[r['minimum_tested_budget'] if r['minimum_tested_budget'] is not None else np.nan for r in group]
        ax.plot([r['test_noise'] for r in group],values,drawstyle='steps-post',
                color=color,lw=1.8,marker='.',ms=3,label=rf'$\varepsilon={eps:.2f}$')
    ax.set_xlim(0,.18);ax.set_ylim(3,14.7);ax.set_yticks(BUDGETS)
    ax.set_xlabel(r'Measured noise standard deviation $\eta$')
    ax.set_ylabel('Smallest tested query budget')
    ax.grid(alpha=.17);ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT/'minimum_query_budgets.pdf',bbox_inches='tight')
    fig.savefig(OUT/'minimum_query_budgets.png',dpi=190,bbox_inches='tight')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['evaluate','summarize','plot'],default='evaluate')
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.mode=='plot':
        plot();return
    if args.mode=='summarize':
        summarize();return
    config,specs=setup()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(evaluate_one,(s,config)) for s in specs]
        for future in as_completed(futures):
            print(json.dumps(future.result()),flush=True)
    summarize()


if __name__=='__main__':
    main()
