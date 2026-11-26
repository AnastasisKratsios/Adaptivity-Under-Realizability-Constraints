"""Matched 56-slot query-budget extension and frozen-policy noise frontiers.

python query_scaling.py --mode check
python query_scaling.py --mode run --workers 3
python query_scaling.py --mode continue --budgets 14 28 56 --workers 3
python query_scaling.py --mode summarize
python query_scaling.py --mode plot

Primary: 1500 guided updates + 5000 joint updates for every budget/seed.
Continuation: 5000 more joint updates at the terminal learning rate, keeping
optimizer moments and random-generator states. It is a separate diagnostic.
Checkpoint selection always uses validation noise 0.08, never test results.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import hashlib
import json
from pathlib import Path
import time

import agentic as ag
import query_budget as qb
from query_noise_frontier import crossing

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'query_scaling'
torch, np, nn = ag.torch, ag.np, ag.nn
SLOTS = 56
BUDGETS = [8, 14, 20, 28, 40, 56]
SEEDS = [0, 1, 2]
NOISE = sorted(set([round(i*.005, 3) for i in range(61)] + [.001, .0025]))
THRESHOLDS = [.10, .15, .20, .25]
LEVEL = .08
METRICS_SAVED = ['grid_sup', 'any_moving_hit', 'min_address_error', 'moving_query_count']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    qb.write_json(path, value)


def model_key(n, seed, stage='primary'):
    return f'{stage}_value_guided_n{n}_seed{seed}'


class ScalingLearner(qb.BudgetLearner):
    """Same policy/decoder as BudgetLearner, with explicit history capacity."""
    def __init__(self, budget, slots=SLOTS):
        nn.Module.__init__(self)
        assert 3 <= budget <= slots
        self.method, self.budget, self.slots = 'guided', budget, slots
        self.register_buffer('base_locations', qb.reference_grid(budget))
        self.decoder = ag.mlp(3*slots+1, 64, 3)
        self.query_map = ag.mlp(3*slots, 32, 2)
        nn.init.zeros_(self.query_map[-1].weight)
        nn.init.zeros_(self.query_map[-1].bias)

    def features(self, context):
        batch, used, _ = context.shape
        assert used <= self.slots
        padding = context.new_zeros(batch, self.slots-used, 2)
        values = torch.cat((2*context-1, padding), dim=1).flatten(1)
        valid = torch.cat((context.new_ones(batch, used),
                           context.new_zeros(batch, self.slots-used)), dim=1)
        return torch.cat((values, valid), dim=1)


def data(count=512, repeats=8, validation=False):
    latent, prefix = qb.data(count, repeats, validation)
    assert prefix.shape[-1] == 14
    seed = 385003 if validation else 485003
    extra = torch.randn(repeats, count, SLOTS-14,
                        generator=torch.Generator().manual_seed(seed))
    return latent, torch.cat((prefix, extra), dim=2)


def training_noise(batch, budget, prefix_rng, extra_rng):
    # Separate streams retain all earlier 14-slot noise draws exactly, while
    # paired prefixes are identical across every newly trained budget.
    first = torch.randn(batch, 14, generator=prefix_rng)
    extra = torch.randn(batch, SLOTS-14, generator=extra_rng)
    return LEVEL*torch.cat((first, extra), dim=1)[:, :budget]


def setup():
    base = read(ROOT/'query_budget_extended/config.json')
    config = {k: base[k] for k in ['depth', 'delta', 'steps', 'batch_tasks',
              'validation_tasks', 'test_tasks', 'validate_every',
              'decoder_warmup_steps', 'query_pretrain_steps', 'repeats']}
    config.update(version=1, family='value', method='guided', seeds=SEEDS,
        budgets=BUDGETS, max_queries=SLOTS, parameters=25762,
        pretrain_noise=LEVEL, joint_noise=LEVEL, selection_noise=LEVEL,
        test_noise_levels=NOISE, error_thresholds=THRESHOLDS, ngrid=257,
        continuation_steps=5000, continuation_learning_rate=3e-5,
        task_seed=20261006, test_extra_noise_seed=485003,
        validation_extra_noise_seed=385003,
        initialization_seed_base=4200, training_task_seed_base=60000,
        training_prefix_noise_seed_base=98000, training_extra_noise_seed_base=198000,
        pretrain_task_seed_base=33000, pretrain_prefix_noise_seed_base=43000,
        pretrain_extra_noise_seed_base=143000,
        primary_schedule='1500 pretraining; 5000 joint; cosine LR to 3e-5',
        continuation_schedule='resume final state, optimizer, and RNG; 5000 joint updates at 3e-5',
        source_hashes={name:sha(ROOT/name) for name in
                       ['agentic.py','noise_study.py','query_budget.py']},
        torch=torch.__version__, numpy=np.__version__)
    for name in ['models','resume','histories','training','rows','per_task','progress','checks','examples']:
        (OUT/name).mkdir(parents=True,exist_ok=True)
    if (OUT/'config.json').exists():
        assert read(OUT/'config.json') == config, 'Protocol changed; use a new output directory.'
    else:
        write(OUT/'config.json', config)
    return config


def check(config):
    checks = {}
    latent, normal = data(16, 2)
    old_latent, old_normal = qb.data(16, 2)
    assert torch.equal(latent, old_latent) and torch.equal(normal[:,:,:14], old_normal)
    vl, vn = data(16, 2, True)
    ol, on = qb.data(16, 2, True)
    assert torch.equal(vl, ol) and torch.equal(vn[:,:,:14], on)
    checks['old_test_and_validation_noise_prefixes_bitwise'] = True
    # Verify that generalizing history capacity changes no 14-slot behavior.
    for n in [8, 14]:
        path=ROOT/'query_budget_extended/models'/f'value_guided_n{n}_seed0_noise0p08.pt'
        saved=torch.load(path,map_location='cpu',weights_only=False)
        old=qb.BudgetLearner('guided',n)
        new=ScalingLearner(n,14)
        old.load_state_dict(saved['state_dict']);new.load_state_dict(saved['state_dict'])
        a, aa, _ = qb.evaluate(old,'value',config,LEVEL,latent,normal)
        b, bb, _ = qb.evaluate(new,'value',config,LEVEL,latent,normal)
        assert a==b and all(np.array_equal(aa[k],bb[k]) for k in aa)
    checks['legacy_models_bitwise_checked'] = 2
    checks['legacy_metric_arrays_bitwise_checked'] = 24
    params=[]
    for n in BUDGETS:
        torch.manual_seed(918)
        model=ScalingLearner(n)
        nn.init.normal_(model.query_map[-1].weight,std=.02)
        params.append(sum(p.numel() for p in model.parameters()))
        task=ag.Tasks('value',latent[:4],config['depth'],config['delta'])
        noise=LEVEL*normal[0,:4,:n]
        access=qb.NoisyAccess(task,noise)
        context=model.collect(access,4)
        xx, yy=access.trace()
        assert task.calls==n and torch.allclose(yy,task.values(xx)+noise,atol=1e-6)
        f=model.features(context)
        assert f.shape==(4,3*SLOTS)
        assert torch.all(f[:,2*SLOTS:2*SLOTS+n]==1) and torch.all(f[:,2*SLOTS+n:]==0)
        x=ag.evaluation_points(task,33)
        loss=((model.reconstruct(context,x)-task.values(x))**2).mean()
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        assert sum(float(p.grad.abs().sum()) for p in model.query_map.parameters() if p.grad is not None)>0
        changed=noise.clone();changed[:,3:]+=.3
        other=ag.Tasks('value',latent[:4],config['depth'],config['delta'])
        future=model.collect(qb.NoisyAccess(other,changed),4)
        assert torch.equal(context[:,:4,0],future[:,:4,0])
        changed=noise.clone();changed[:,0]+=.4
        other=ag.Tasks('value',latent[:4],config['depth'],config['delta'])
        response=model.collect(qb.NoisyAccess(other,changed),4)
        assert not torch.equal(context[:,1,0],response[:,1,0])
    assert set(params)=={config['parameters']}
    checks.update(budgets_checked=BUDGETS,parameters_per_budget=params,
                  exact_query_counts=True,causal_query_maps=True,
                  noisy_response_identity=True,finite_query_gradients=True,
                  padded_history_masks=True)
    # The first-crossing convention must not skip an earlier failed interval.
    assert crossing([0,.1,.2],[.05,.20,.04],.1)['noise'] < .1
    assert crossing([0,.1],[.2,.3],.1)['status']=='not_reached_at_zero'
    assert crossing([0,.1],[.05,.08],.1)['status']=='right_censored'
    write(OUT/'checks/implementation.json',checks)
    print(json.dumps(checks),flush=True)


def pretrain(model, seed, config, key):
    rng=torch.Generator().manual_seed(config['pretrain_task_seed_base']+seed)
    nr=torch.Generator().manual_seed(config['pretrain_prefix_noise_seed_base']+seed)
    er=torch.Generator().manual_seed(config['pretrain_extra_noise_seed_base']+seed)
    optimizer=torch.optim.Adam(model.query_map.parameters(),lr=1e-3)
    model.train()
    for step in range(config['query_pretrain_steps']):
        task=ag.Tasks('value',torch.rand(128,3,generator=rng),config['depth'],config['delta'])
        noise=training_noise(128,model.budget,nr,er)
        context=model.collect(qb.NoisyAccess(task,noise),task.batch)
        loss=((context[:,1,0]-.25)**2).mean()
        loss+=((context[:,2:,0]-task.address[:,None])**2).mean()
        assert torch.isfinite(loss)
        optimizer.zero_grad();loss.backward();optimizer.step()
        if (step+1)%500==0:
            write(OUT/'progress'/f'{key}.json',dict(stage='pretraining',step=step+1,
                                                  query_loss=float(loss.detach())))


def train_one(job):
    n,seed,stage,config=job
    key=model_key(n,seed,stage)
    done=OUT/'training'/f'{key}.json'
    checkpoint=OUT/'models'/f'{key}.pt'
    if done.exists():
        saved=read(done)
        assert saved['config']==config and saved['checkpoint_sha256']==sha(checkpoint)
        return dict(key=key,cached=True)
    start=time.perf_counter()
    torch.manual_seed(config['initialization_seed_base']+seed)
    model=ScalingLearner(n)
    assert sum(p.numel() for p in model.parameters())==config['parameters']
    queries=list(model.query_map.parameters())
    optimizer=torch.optim.Adam([{'params':model.decoder.parameters(),'lr':1e-3},
                                {'params':queries,'lr':3e-4}])
    rng=torch.Generator().manual_seed(config['training_task_seed_base']+seed)
    nr=torch.Generator().manual_seed(config['training_prefix_noise_seed_base']+seed)
    er=torch.Generator().manual_seed(config['training_extra_noise_seed_base']+seed)
    if stage=='primary':
        pretrain(model,seed,config,key)
        begin,stop=0,config['steps']
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=stop,eta_min=3e-5)
        best_score,best_step,best_state=float('inf'),0,None
        history=[]
    else:
        assert stage=='continued'
        parent_key=model_key(n,seed)
        parent=torch.load(OUT/'resume'/f'{parent_key}.pt',map_location='cpu',weights_only=False)
        assert parent['config']==config and parent['budget']==n and parent['seed']==seed
        model.load_state_dict(parent['final_state'])
        optimizer.load_state_dict(parent['optimizer'])
        for group in optimizer.param_groups:
            assert abs(group['lr']-config['continuation_learning_rate'])<1e-12
            group['lr']=config['continuation_learning_rate']
        rng.set_state(parent['task_rng']);nr.set_state(parent['prefix_rng']);er.set_state(parent['extra_rng'])
        begin=config['steps'];stop=begin+config['continuation_steps'];scheduler=None
        selected=torch.load(OUT/'models'/f'{parent_key}.pt',map_location='cpu',weights_only=False)
        best_score,best_step,best_state=selected['best_validation_error'],selected['best_step'],selected['state_dict']
        history=read(OUT/'histories'/f'{parent_key}.json')
    val, val_noise=data(config['validation_tasks'],4,True)
    for step in range(begin,stop+1):
        if step%config['validate_every']==0 or step==stop:
            metrics,_,_=qb.evaluate(model,'value',config,LEVEL,val,val_noise,ngrid=129)
            if not history or step>history[-1]['step']:
                history.append(dict(step=step,**metrics))
            else:
                assert all(metrics[k]==history[-1][k] for k in metrics)
            if metrics['mean_grid_sup']<best_score:
                best_score,best_step=metrics['mean_grid_sup'],step
                best_state=copy.deepcopy(model.state_dict())
            write(OUT/'histories'/f'{key}.json',history)
            write(OUT/'progress'/f'{key}.json',dict(stage='joint_training',step=step,
                validation_error=metrics['mean_grid_sup'],best_step=best_step,best_error=best_score,
                seconds=time.perf_counter()-start))
            print(json.dumps(dict(key=key,step=step,validation_error=round(metrics['mean_grid_sup'],5))),flush=True)
            if step==stop: break
        model.train()
        task=ag.Tasks('value',torch.rand(config['batch_tasks'],3,generator=rng),config['depth'],config['delta'])
        noise=training_noise(config['batch_tasks'],n,nr,er)
        context=model.collect(qb.NoisyAccess(task,noise),task.batch)
        assert task.calls==n
        x=ag.training_points(task,rng)
        squared=(model.reconstruct(context,x)-task.values(x).detach())**2
        loss=.5*squared.mean()+.5*squared.topk(4,dim=1).values.mean()
        assert torch.isfinite(loss)
        optimizer.zero_grad();loss.backward()
        if step<config['decoder_warmup_steps']:
            for p in queries:p.grad=None
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        optimizer.step()
        if scheduler is not None:scheduler.step()
    final_state=copy.deepcopy(model.state_dict())
    torch.save(dict(final_state=final_state,optimizer=optimizer.state_dict(),task_rng=rng.get_state(),
        prefix_rng=nr.get_state(),extra_rng=er.get_state(),config=config,budget=n,seed=seed,step=stop),
        OUT/'resume'/f'{key}.pt')
    torch.save(dict(state_dict=best_state,best_step=best_step,best_validation_error=best_score,
        config=config,budget=n,seed=seed,stage=stage,family='value',method='guided'),checkpoint)
    row=dict(key=key,budget=n,seed=seed,stage=stage,config=config,best_step=best_step,
        best_validation_error=best_score,training_seconds=time.perf_counter()-start,
        checkpoint_sha256=sha(checkpoint),checkpoint=checkpoint.relative_to(ROOT).as_posix())
    write(done,row)
    write(OUT/'progress'/f'{key}.json',dict(stage='training_complete',step=stop,best_step=best_step,
                                         best_error=best_score,seconds=row['training_seconds']))
    return {k:v for k,v in row.items() if k not in ['config','checkpoint_sha256','checkpoint']}


def evaluate_one(job):
    n,seed,stage,config=job
    key=model_key(n,seed,stage);path=OUT/'models'/f'{key}.pt';digest=sha(path)
    saved=torch.load(path,map_location='cpu',weights_only=False)
    assert saved['config']==config
    assert (saved['budget'],saved['seed'],saved['stage'],saved['family'],saved['method']) == (n,seed,stage,'value','guided')
    model=ScalingLearner(n);model.load_state_dict(saved['state_dict'])
    latent,standard=data(config['test_tasks'],config['repeats'])
    count=0
    for level in NOISE:
        row_key=f'{key}_test{qb.level_key(level)}'
        row_directory=OUT/'rows' if stage=='primary' else OUT/'rows/continued'
        done=row_directory/f'{row_key}.json'
        if done.exists():
            row=read(done)
            assert row['checkpoint_sha256']==digest and (OUT/'per_task'/row['per_task_file']).exists()
            continue
        metrics,arrays,examples=qb.evaluate(model,'value',config,level,latent,standard,
                                          keep_traces=level in [0.,.08,.16,.24,.30])
        np.savez_compressed(OUT/'per_task'/f'{row_key}.npz',**{m:arrays[m] for m in METRICS_SAVED})
        if examples:write(OUT/'examples'/f'{row_key}.json',examples)
        write(done,dict(stage=stage,budget=n,seed=seed,test_noise=level,best_step=saved['best_step'],
            checkpoint_sha256=digest,parameters=config['parameters'],tasks=config['test_tasks'],
            repeats=config['repeats'],per_task_file=f'{row_key}.npz',**metrics))
        count+=1
    return dict(key=key,new_test_levels=count)


def fit_power(points, min_budget):
    chosen=[r for r in points if r['budget']>=min_budget and r['status']=='bracketed' and r['noise']>0]
    if len(chosen)<3:return dict(points=len(chosen),exponent=None)
    x=np.log([r['budget'] for r in chosen]);y=np.log([r['noise'] for r in chosen])
    slope,intercept=np.polyfit(x,y,1);residual=y-intercept-slope*x
    return dict(points=len(chosen),budgets=[r['budget'] for r in chosen],exponent=float(slope),
        coefficient=float(np.exp(intercept)),r_squared=1-float(residual@residual)/float(((y-y.mean())**2).sum()))


def summarize():
    config=read(OUT/'config.json')
    rows=sorted([read(p) for p in (OUT/'rows').rglob('*.json')],key=lambda r:(r['stage'],r['budget'],r['seed'],r['test_noise']))
    primary=[r for r in rows if r['stage']=='primary']
    assert len(primary)==len(BUDGETS)*len(SEEDS)*len(NOISE)
    summary=[];frontiers=[];requirements=[];fits=[];array_count=0;histories=[]
    for stage in sorted({r['stage'] for r in rows}):
        group=[r for r in rows if r['stage']==stage]
        budgets=sorted({r['budget'] for r in group})
        assert len(group)==len(budgets)*3*len(NOISE)
        index={(r['budget'],r['seed'],r['test_noise']):r for r in group}
        assert len(index)==len(group)
        curves={}
        for n in budgets:
            seeds=[]
            for seed in SEEDS:
                key=model_key(n,seed,stage)
                training=read(OUT/'training'/f'{key}.json')
                digest=sha(OUT/'models'/f'{key}.pt')
                assert training['checkpoint_sha256']==digest
                h=read(OUT/'histories'/f'{key}.json')
                best=min(h,key=lambda r:r['mean_grid_sup'])
                assert training['best_step']==best['step'] and training['best_validation_error']==best['mean_grid_sup']
                histories.append(dict(stage=stage,budget=n,seed=seed,best_step=best['step'],
                    best_validation_error=best['mean_grid_sup'],last_step=h[-1]['step'],
                    final_validation_error=h[-1]['mean_grid_sup'],
                    last_interval_improvement=h[-2]['mean_grid_sup']-h[-1]['mean_grid_sup']))
                curve=[]
                for eta in NOISE:
                    r=index[n,seed,eta]
                    assert r['checkpoint_sha256']==digest and r['parameters']==config['parameters']
                    arrays=np.load(OUT/'per_task'/r['per_task_file'])
                    for metric in METRICS_SAVED:
                        a=arrays[metric]
                        assert a.shape==(8,512) and np.isfinite(a).all() and float(a.mean())==r['mean_'+metric]
                        if eta==0:assert np.array_equal(a,np.broadcast_to(a[0],a.shape))
                        array_count+=1
                    curve.append(r['mean_grid_sup'])
                seeds.append(curve)
            curves[n]=np.asarray(seeds)
            for j,eta in enumerate(NOISE):
                v=curves[n][:,j]
                summary.append(dict(stage=stage,budget=n,test_noise=eta,mean_grid_sup=float(v.mean()),
                    seed_sd_grid_sup=float(v.std(ddof=1)),seed_means_grid_sup=v.tolist()))
        for eps in THRESHOLDS:
            for n in budgets:
                for seed in ['mean',0,1,2]:
                    v=curves[n].mean(0) if seed=='mean' else curves[n][seed]
                    frontiers.append(dict(stage=stage,error_threshold=eps,budget=n,seed=seed,clean_error=float(v[0]),
                                          **crossing(NOISE,v,eps)))
            for j,eta in enumerate(NOISE):
                feasible=[n for n in budgets if max(curves[n].mean(0)[:j+1])<=eps]
                requirements.append(dict(stage=stage,error_threshold=eps,test_noise=eta,
                    minimum_tested_budget=min(feasible) if feasible else None,
                    status='attained' if feasible else 'not_attained_in_tested_range'))
            points=[r for r in frontiers if r['stage']==stage and r['error_threshold']==eps and r['seed']=='mean']
            pair_slopes=[]
            for left,right in [(14,28),(28,56)]:
                a=[r for r in points if r['budget']==left and r['status']=='bracketed']
                b=[r for r in points if r['budget']==right and r['status']=='bracketed']
                if a and b:
                    ratio=b[0]['noise']/a[0]['noise']
                    pair_slopes.append(dict(budgets=[left,right],noise_tolerance_ratio=ratio,
                                            exponent=float(np.log(ratio)/np.log(right/left))))
            fits.append(dict(stage=stage,error_threshold=eps,all_bracketed=fit_power(points,8),
                budgets_14_and_above=fit_power(points,14),budgets_20_and_above=fit_power(points,20),
                successive_doublings=pair_slopes,
                note='Descriptive log-log fits, excluding clean-floor failures and right-censoring; no extrapolation.'))
    for name,content in [('results',rows),('summary',summary),('frontiers',frontiers),
                         ('query_requirements',requirements),('scaling_diagnostics',fits),('convergence',histories)]:
        write(OUT/f'{name}.json',content)
    for name,content in [('summary',summary),('frontiers',frontiers),('query_requirements',requirements),('convergence',histories)]:
        fields=list(dict.fromkeys(k for r in content for k in r))
        with (OUT/f'{name}.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(content)
    primary_runs=sum(r['stage']=='primary' for r in histories)
    audit=dict(primary_training_runs=primary_runs,continued_training_runs=len(histories)-primary_runs,
        primary_measurements=len(primary),total_measurements=len(rows),noise_levels=len(NOISE),
        saved_metric_arrays_checked=array_count,parameters_at_every_budget=config['parameters'],
        checkpoints_unchanged=True,validation_checkpoint_selection_checked=True,
        all_seeds_retained=True,test_used_for_checkpoint_selection=False)
    write(OUT/'audit.json',audit)
    print(json.dumps(audit),flush=True)


def audit_replay():
    """Recompute selected-checkpoint validation and one saved test condition."""
    config=read(OUT/'config.json')
    latent,standard=data(config['test_tasks'],config['repeats'])
    val,val_noise=data(config['validation_tasks'],4,True)
    records=[]
    for path in sorted((OUT/'training').glob('*.json')):
        r=read(path);key=r['key']
        saved=torch.load(OUT/'models'/f'{key}.pt',map_location='cpu',weights_only=False)
        assert saved['config']==config
        assert (saved['budget'],saved['seed'],saved['stage'])==(r['budget'],r['seed'],r['stage'])
        assert sha(OUT/'models'/f'{key}.pt')==r['checkpoint_sha256']
        model=ScalingLearner(r['budget']);model.load_state_dict(saved['state_dict'])
        metrics,_,_=qb.evaluate(model,'value',config,LEVEL,val,val_noise,ngrid=129)
        assert metrics['mean_grid_sup']==r['best_validation_error']==saved['best_validation_error']
        row_directory=OUT/'rows' if r['stage']=='primary' else OUT/'rows/continued'
        row=read(row_directory/f'{key}_test0p08.json')
        means,arrays,_=qb.evaluate(model,'value',config,LEVEL,latent,standard)
        reference=np.load(OUT/'per_task'/row['per_task_file'])
        assert all(means[k]==row[k] for k in means)
        assert all(np.array_equal(arrays[k],reference[k]) for k in METRICS_SAVED)
        records.append(dict(key=key,checkpoint_sha256=r['checkpoint_sha256'],
            validation_bitwise=True,test_means_bitwise=True,test_arrays_bitwise=len(METRICS_SAVED)))
        print(json.dumps(dict(audited=key)),flush=True)
    write(OUT/'checks/checkpoint_replay.json',dict(models=len(records),
        arrays=sum(r['test_arrays_bitwise'] for r in records),records=records))


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#147D86','#4267A7','#C47716','#8556A5']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42})
    rows=read(OUT/'frontiers.json')
    fig,ax=plt.subplots(figsize=(7.25,4.1))
    for eps,color in zip(THRESHOLDS,colors):
        for seed in [0,1,2]:
            g=[r for r in rows if r['stage']=='primary' and r['error_threshold']==eps and r['seed']==seed]
            ax.plot([r['noise'] if r['status']=='bracketed' else np.nan for r in g],
                    [r['budget'] for r in g],color=color,alpha=.40,ls='',marker='.',ms=4)
        g=[r for r in rows if r['stage']=='primary' and r['error_threshold']==eps and r['seed']=='mean']
        ax.plot([r['noise'] if r['status']=='bracketed' else np.nan for r in g],[r['budget'] for r in g],color=color,lw=2,marker='o',ms=4.5,
                mec=color,mfc='white',label=rf'$\varepsilon={eps:.2f}$')
        cens=[r for r in rows if r['stage']=='primary' and r['error_threshold']==eps and r['seed']=='mean' and r['status']=='right_censored']
        ax.scatter([r['noise'] for r in cens],[r['budget'] for r in cens],marker='>',s=45,color=color)
    ax.axvline(LEVEL,color='#969EA4',lw=1,ls='--',zorder=0)
    largest=max(r['noise'] for r in rows if r['stage']=='primary' and r['noise'] is not None)
    ax.set_xlim(0,min(.31,np.ceil(largest/.025)*.025+.005))
    ax.set_ylim(5,59);ax.set_yticks(BUDGETS)
    ax.set_xlabel(r'Observation noise standard deviation $\eta$');ax.set_ylabel(r'Query budget $N$')
    ax.grid(alpha=.17)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,title='Mean reconstruction-error threshold',loc='upper center',
               bbox_to_anchor=(.54,1.01),ncol=4,frameon=False,fontsize=9,title_fontsize=9)
    fig.tight_layout(rect=(0,0,1,.89))
    for ext in ['pdf','png']:fig.savefig(OUT/f'noise_query_frontiers.{ext}',dpi=190,bbox_inches='tight')
    plt.close(fig)

    history=read(OUT/'convergence.json')
    fig,axes=plt.subplots(1,2,figsize=(7.25,3.0))
    palette=plt.get_cmap('viridis')(np.linspace(.10,.85,len(BUDGETS)))
    for n,color in zip(BUDGETS,palette):
        for seed in SEEDS:
            h=read(OUT/'histories'/f'{model_key(n,seed)}.json')
            axes[0].plot([r['step'] for r in h],[r['mean_grid_sup'] for r in h],color=color,alpha=.65,lw=1)
        axes[0].plot([],[],color=color,label=f'N={n}')
    summary=read(OUT/'summary.json')
    for stage,label,marker,color in [('primary','5,000 updates','o','#147D86'),('continued','10,000 updates','s','#C47716')]:
        g=[r for r in summary if r['stage']==stage and r['test_noise']==.08]
        if g:axes[1].errorbar([r['budget'] for r in g],[r['mean_grid_sup'] for r in g],
                 yerr=[r['seed_sd_grid_sup'] for r in g],color=color,marker=marker,ms=4,lw=1.2,capsize=2,label=label)
    axes[0].set_xlabel('Joint-training updates');axes[0].set_ylabel('Validation mean error')
    axes[0].set_ylim(bottom=0);axes[0].legend(fontsize=7,ncol=2,frameon=False)
    axes[1].set_xlabel('Query budget');axes[1].set_ylabel(r'Test mean error at $\eta=0.08$')
    axes[1].set_xticks(BUDGETS);axes[1].legend(fontsize=8,frameon=False)
    for ax in axes:ax.grid(alpha=.17)
    fig.tight_layout()
    for ext in ['pdf','png']:fig.savefig(OUT/f'convergence.{ext}',dpi=190,bbox_inches='tight')
    plt.close(fig)


def pool_run(function,jobs,workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(function,job) for job in jobs]):
            print(json.dumps(future.result()),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['check','run','train','evaluate','continue','continue-train','summarize','audit','plot'],default='run')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--budgets',nargs='+',type=int,choices=BUDGETS,default=BUDGETS)
    parser.add_argument('--stage',choices=['primary','continued'],default='primary')
    args=parser.parse_args()
    if args.mode=='plot':plot();return
    if args.mode=='summarize':summarize();return
    if args.mode=='audit':audit_replay();return
    config=setup()
    if args.mode=='check':check(config);return
    stage='continued' if args.mode in ['continue','continue-train'] else args.stage
    jobs=[(n,s,stage,config) for n in args.budgets for s in SEEDS]
    if args.mode in ['run','train','continue','continue-train']:pool_run(train_one,jobs,args.workers)
    if args.mode in ['run','evaluate','continue']:pool_run(evaluate_one,jobs,args.workers)
    if args.mode in ['run','evaluate','continue'] and not (args.mode=='evaluate' and args.budgets!=BUDGETS):
        summarize()


if __name__=='__main__':main()
