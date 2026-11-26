"""Matched frontier comparison across value and address task families.

Run --mode check, then --mode run --workers 6. The four-budget pilot uses
N=3,6,14,26 and three seeds. Earlier hard-value checkpoints are reused
unchanged; all other agents are trained afresh. No earlier study is edited.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import time

import agentic as ag
import query_budget as qb
import query_scaling as qs
from query_noise_frontier import crossing

torch, np, nn = ag.torch, ag.np, ag.nn
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'task_family_frontiers'
REFERENCE = ROOT / 'uniform_query_frontier_26'
BUDGETS = [3, 6, 14, 26]
SEEDS = [0, 1, 2]
SLOTS = 26
CONDITIONS = {
    'simple_value': ('value_linear', 'guided'),
    'hard_value': ('value', 'guided'),
    'simple_address': ('address_linear', 'guided'),
    'hard_address': ('address', 'guided'),
    'supplied_address': ('address', 'supplied'),
}
LABELS = {
    'simple_value': 'Simple value', 'hard_value': 'Hard value',
    'simple_address': 'Simple address', 'hard_address': 'Hard address: learned map',
    'supplied_address': 'Hard address: supplied map',
}
NOISE = qs.NOISE
THRESHOLDS = qs.THRESHOLDS
qs.SLOTS = SLOTS
qs.LEVEL = .08


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key_for(condition, budget, seed):
    return f'{condition}_n{budget}_seed{seed}'


class SuppliedLearner(qs.ScalingLearner):
    """Known address rule after N-2 measured copies of the address cue.

    Calls 1,...,N-2 measure x=0. Call N-1 measures x=1/4. Call N measures
    2/3 + tau^5(clip(mean(first N-2 responses),0,1))/3. All raw responses
    enter a learned decoder. The decoder width nearly matches the total
    parameter count of the learned-policy agent (17095 versus 17122).
    """
    def __init__(self, budget, depth=4):
        nn.Module.__init__(self)
        self.budget, self.slots, self.depth = budget, SLOTS, depth
        self.method = 'supplied'
        self.decoder = ag.mlp(3*SLOTS+1, 74, 3)

    def collect(self, query, batch):
        records = []
        for _ in range(self.budget-2):
            x = torch.zeros(batch)
            records.append(torch.stack((x, query(x)), dim=1))
        estimate = torch.stack([record[:, 1] for record in records], dim=1).mean(1)
        x = torch.full((batch,), .25)
        records.append(torch.stack((x, query(x)), dim=1))
        x = 2/3 + ag.tent(estimate.clamp(0, 1), self.depth+1)/3
        records.append(torch.stack((x, query(x)), dim=1))
        return torch.stack(records, dim=1)


def make_model(condition, budget, config):
    if CONDITIONS[condition][1] == 'supplied':
        return SuppliedLearner(budget, config['depth'])
    return qs.ScalingLearner(budget, SLOTS)


def configuration():
    base = read(REFERENCE/'config.json')
    names = ['depth', 'delta', 'steps', 'batch_tasks', 'validation_tasks',
             'test_tasks', 'validate_every', 'decoder_warmup_steps',
             'query_pretrain_steps', 'repeats', 'initialization_seed_base',
             'training_task_seed_base', 'training_prefix_noise_seed_base',
             'training_extra_noise_seed_base', 'pretrain_task_seed_base',
             'pretrain_prefix_noise_seed_base', 'pretrain_extra_noise_seed_base']
    config = {name: base[name] for name in names}
    config.update(study='task_family_frontiers', version=1, budgets=BUDGETS,
        seeds=SEEDS, conditions=CONDITIONS, history_slots=SLOTS,
        guided_parameters=17122, supplied_parameters=17095,
        pretrain_batch_tasks=128, train_noise=.08, validation_noise=.08,
        test_noise_levels=NOISE, error_thresholds=THRESHOLDS, ngrid=257,
        guided_protocol='1500 supervised query updates, then 10000 joint updates; all batches 128 fresh tasks.',
        supplied_protocol='N-2 copies of first cue, average and clip to [0,1], one second-cue call, one call at supplied tau^5 address. Decoder width 74; 10000 decoder updates, no query-pretraining stage.',
        supplied_allocation_selection='Fixed before training or test evaluation; no allocation selection.',
        loss='Half mean squared error plus half mean of four largest pointwise squared errors per task.',
        checkpoint_selection='Minimum 128-task, 4-repetition validation mean grid-maximum error at noise .08, evaluated every 1000 updates. One frozen checkpoint for every test-noise level.',
        test_protocol='512 common held-out tasks, eight common Gaussian repetitions; 257-point grid augmented by task landmarks. Spatial maximum before averaging; seed means averaged before frontier crossings.',
        inherited_reference='Hard-value models and measurements at the same four budgets, copied from uniform_query_frontier_26 without changes.',
        source_hashes={name:sha(ROOT/name) for name in [
            'agentic.py','noise_study.py','query_budget.py','query_scaling.py',
            'query_noise_frontier.py','task_family_frontiers.py']},
        torch=torch.__version__, numpy=np.__version__)
    return config


def setup(config):
    for name in ['models','resume','training','histories','rows','per_task','progress','checks']:
        (OUT/name).mkdir(parents=True, exist_ok=True)
    path = OUT/'config.json'
    if path.exists():
        assert read(path) == json.loads(json.dumps(config)), 'Frozen protocol changed.'
    else:
        write(path, config)


def streams(stage, seed, config):
    return tuple(torch.Generator().manual_seed(config[f'{stage}_{name}_seed_base']+seed)
                 for name in ['task','prefix_noise','extra_noise'])


def measured_batch(family, batch, budget, config, rng, nr, er):
    task = ag.Tasks(family, torch.rand(batch,3,generator=rng), config['depth'], config['delta'])
    noise = qs.training_noise(batch, budget, nr, er)
    return task, qb.NoisyAccess(task, noise)


def pretrain(model, family, seed, config, key):
    rng,nr,er = streams('pretrain',seed,config)
    optimizer = torch.optim.Adam(model.query_map.parameters(), lr=1e-3)
    model.train()
    for step in range(config['query_pretrain_steps']):
        task,access = measured_batch(family,128,model.budget,config,rng,nr,er)
        context = model.collect(access,task.batch)
        loss = ((context[:,1,0]-.25)**2).mean()
        loss += ((context[:,2:,0]-task.address[:,None])**2).mean()
        assert torch.isfinite(loss)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if (step+1)%500 == 0:
            write(OUT/'progress'/f'{key}.json', dict(stage='guidance',step=step+1,loss=float(loss.detach())))


def train_one(job):
    condition,n,seed,config = job
    family,method = CONDITIONS[condition]
    key = key_for(condition,n,seed)
    done,checkpoint = OUT/'training'/f'{key}.json', OUT/'models'/f'{key}.pt'
    if done.exists():
        record=read(done)
        assert record['checkpoint_sha256']==sha(checkpoint)
        return dict(key=key,cached=True)
    start=time.perf_counter()
    torch.manual_seed(config['initialization_seed_base']+seed)
    model=make_model(condition,n,config)
    expected=config['supplied_parameters' if method=='supplied' else 'guided_parameters']
    assert sum(p.numel() for p in model.parameters())==expected
    queries=list(model.query_map.parameters()) if method=='guided' else []
    groups=[{'params':model.decoder.parameters(),'lr':1e-3}]
    if queries: groups.append({'params':queries,'lr':3e-4})
    optimizer=torch.optim.Adam(groups)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['steps'],eta_min=3e-5)
    rng,nr,er=streams('training',seed,config)
    best_score,best_step,best_state=float('inf'),0,None
    history=[]; begin=0; elapsed=0.
    resume_path=OUT/'resume'/f'{key}.pt'
    if resume_path.exists():
        state=torch.load(resume_path,map_location='cpu',weights_only=False)
        assert state['config']==config and state['condition']==condition
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        rng.set_state(state['task_rng']); nr.set_state(state['prefix_rng']); er.set_state(state['extra_rng'])
        best_score,best_step,best_state=state['best_score'],state['best_step'],state['best_state']
        history,begin,elapsed=state['history'],state['step'],state['seconds']
    elif method=='guided':
        pretrain(model,family,seed,config,key)
    val,standard=qs.data(config['validation_tasks'],4,True)
    for step in range(begin,config['steps']+1):
        if step%config['validate_every']==0 or step==config['steps']:
            metrics,_,_=qb.evaluate(model,family,config,.08,val,standard,ngrid=129)
            if not history or step>history[-1]['step']:
                history.append(dict(step=step,**metrics))
            else:
                assert all(metrics[k]==history[-1][k] for k in metrics)
            if metrics['mean_grid_sup']<best_score:
                best_score,best_step,best_state=metrics['mean_grid_sup'],step,copy.deepcopy(model.state_dict())
            write(OUT/'histories'/f'{key}.json',history)
            seconds=elapsed+time.perf_counter()-start
            write(OUT/'progress'/f'{key}.json',dict(stage='training',step=step,best_step=best_step,best_error=best_score,seconds=seconds))
            tmp=resume_path.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                task_rng=rng.get_state(),prefix_rng=nr.get_state(),extra_rng=er.get_state(),config=config,
                condition=condition,step=step,best_score=best_score,best_step=best_step,best_state=best_state,
                history=history,seconds=seconds),tmp)
            tmp.replace(resume_path)
            print(json.dumps(dict(key=key,step=step,validation_error=round(metrics['mean_grid_sup'],5))),flush=True)
            if step==config['steps']: break
        model.train()
        task,access=measured_batch(family,config['batch_tasks'],n,config,rng,nr,er)
        context=model.collect(access,task.batch)
        assert task.calls==n
        x=ag.training_points(task,rng)
        squared=(model.reconstruct(context,x)-task.values(x).detach())**2
        loss=.5*squared.mean()+.5*squared.topk(4,dim=1).values.mean()
        assert torch.isfinite(loss)
        optimizer.zero_grad(); loss.backward()
        if step<config['decoder_warmup_steps']:
            for parameter in queries: parameter.grad=None
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        optimizer.step(); scheduler.step()
    torch.save(dict(state_dict=best_state,best_step=best_step,best_validation_error=best_score,
        config=config,condition=condition,family=family,method=method,budget=n,seed=seed),checkpoint)
    record=dict(condition=condition,family=family,method=method,budget=n,seed=seed,key=key,
        config=config,parameters=expected,best_step=best_step,best_validation_error=best_score,
        training_seconds=elapsed+time.perf_counter()-start,checkpoint_sha256=sha(checkpoint),
        origin='new training',joint_updates=config['steps'],guidance_updates=config['query_pretrain_steps'] if queries else 0)
    write(done,record)
    write(OUT/'progress'/f'{key}.json',dict(stage='training_complete',step=config['steps'],best_error=best_score))
    return dict(key=key,best_error=best_score,seconds=record['training_seconds'])


def import_reference(config):
    reference_config=read(REFERENCE/'config.json')
    shared=['depth','delta','steps','batch_tasks','validation_tasks','test_tasks','validate_every',
            'decoder_warmup_steps','query_pretrain_steps','repeats']
    assert all(config[name]==reference_config[name] for name in shared)
    for name,digest in reference_config['source_hashes'].items():
        assert sha(ROOT/name)==digest,name
    records=[]
    for n in BUDGETS:
        for seed in SEEDS:
            old_key=qs.model_key(n,seed); key=key_for('hard_value',n,seed)
            model_source=REFERENCE/'models'/f'{old_key}.pt'
            training=read(REFERENCE/'training'/f'{old_key}.json')
            assert training['checkpoint_sha256']==sha(model_source)
            shutil.copy2(model_source,OUT/'models'/f'{key}.pt')
            shutil.copy2(REFERENCE/'histories'/f'{old_key}.json',OUT/'histories'/f'{key}.json')
            write(OUT/'training'/f'{key}.json',dict(condition='hard_value',family='value',method='guided',
                budget=n,seed=seed,key=key,parameters=17122,best_step=training['best_step'],
                best_validation_error=training['best_validation_error'],checkpoint_sha256=sha(model_source),
                origin='unchanged earlier hard-value run',source_checkpoint=model_source.relative_to(ROOT).as_posix(),
                joint_updates=10000,guidance_updates=1500))
            for level in NOISE:
                suffix=f'_test{qb.level_key(level)}'
                row=read(REFERENCE/'rows'/f'{old_key}{suffix}.json')
                source=REFERENCE/'per_task'/row['per_task_file']
                new_file=f'{key}{suffix}.npz'
                shutil.copy2(source,OUT/'per_task'/new_file)
                row.update(condition='hard_value',family='value',method='guided',
                    per_task_file=new_file,origin='unchanged earlier hard-value measurement')
                write(OUT/'rows'/f'{key}{suffix}.json',row)
            records.append(dict(key=key,checkpoint_sha256=sha(model_source),levels=len(NOISE)))
    write(OUT/'checks/reference_import.json',records)


def evaluate_one(job):
    condition,n,seed,config=job
    key=key_for(condition,n,seed); path=OUT/'models'/f'{key}.pt'
    saved=torch.load(path,map_location='cpu',weights_only=False); digest=sha(path)
    model=make_model(condition,n,config); model.load_state_dict(saved['state_dict'])
    latent,standard=qs.data(config['test_tasks'],config['repeats'])
    count=0
    for level in NOISE:
        row_key=f'{key}_test{qb.level_key(level)}'; done=OUT/'rows'/f'{row_key}.json'
        if done.exists():
            assert read(done)['checkpoint_sha256']==digest
            continue
        metrics,arrays,_=qb.evaluate(model,CONDITIONS[condition][0],config,level,latent,standard)
        filename=f'{row_key}.npz'
        np.savez_compressed(OUT/'per_task'/filename,grid_sup=arrays['grid_sup'])
        write(done,dict(condition=condition,family=CONDITIONS[condition][0],method=CONDITIONS[condition][1],
            budget=n,seed=seed,test_noise=level,best_step=saved['best_step'],checkpoint_sha256=digest,
            parameters=sum(p.numel() for p in model.parameters()),tasks=config['test_tasks'],repeats=config['repeats'],
            per_task_file=filename,origin='new evaluation',**metrics))
        count+=1
        if count%10==0:
            write(OUT/'progress'/f'{key}.json',dict(stage='evaluation',levels_done=count,total_levels=len(NOISE)))
    write(OUT/'progress'/f'{key}.json',dict(stage='complete',total_levels=len(NOISE)))
    return dict(key=key,new_test_levels=count)


def run_one(job):
    training=train_one(job)
    evaluation=evaluate_one(job)
    return dict(training=training,evaluation=evaluation)


def check(config):
    latent,standard=qs.data(16,2)
    checks=[]
    for condition in CONDITIONS:
        for n in BUDGETS:
            torch.manual_seed(918)
            model=make_model(condition,n,config)
            if CONDITIONS[condition][1]=='guided':
                nn.init.normal_(model.query_map[-1].weight,std=.02)
            family=CONDITIONS[condition][0]
            task=ag.Tasks(family,latent[:4],config['depth'],config['delta'])
            noise=.08*standard[0,:4,:n]
            access=qb.NoisyAccess(task,noise)
            context=model.collect(access,4)
            locations,responses=access.trace()
            assert task.calls==n and torch.allclose(responses,task.values(locations)+noise,atol=1e-6)
            assert context.shape==(4,n,2) and model.features(context).shape==(4,78)
            modified=noise.clone(); modified[:,-1]+=.25
            other=ag.Tasks(family,latent[:4],config['depth'],config['delta'])
            context2=model.collect(qb.NoisyAccess(other,modified),4)
            assert torch.equal(context[:,:,0],context2[:,:,0]), 'Future response changed a query.'
            if condition=='supplied_address':
                expected=2/3+ag.tent((latent[:4,0]+noise[:,:n-2].mean(1)).clamp(0,1),5)/3
                assert torch.allclose(locations[:,-1],expected,atol=2e-6)
                clean=ag.Tasks(family,latent[:4],config['depth'],config['delta'])
                cc=model.collect(qb.NoisyAccess(clean,torch.zeros_like(noise)),4)
                assert torch.allclose(cc[:,-1,0],clean.address,atol=2e-6)
            x=ag.training_points(task,torch.Generator().manual_seed(117))
            loss=(model.reconstruct(context,x)-task.values(x).detach()).square().mean()
            loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            checks.append(dict(condition=condition,budget=n,parameters=sum(p.numel() for p in model.parameters())))
    # Exact compatibility of the reused model and numerical evaluation path.
    original=read(REFERENCE/'config.json')
    model=make_model('hard_value',3,config)
    saved=torch.load(REFERENCE/'models/primary_value_guided_n3_seed0.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(saved['state_dict'])
    z,normal=qs.data(512,8)
    metrics,arrays,_=qb.evaluate(model,'value',config,.08,z,normal)
    reference=np.load(REFERENCE/'per_task/primary_value_guided_n3_seed0_test0p08.npz')
    assert np.array_equal(arrays['grid_sup'],reference['grid_sup'])
    assert crossing([0,.1,.2],[.05,.2,.04],.1)['noise']<.1
    assert crossing([0,.1],[.2,.3],.1)['status']=='not_reached_at_zero'
    write(OUT/'checks/implementation.json',dict(exact_query_counts=True,causal=True,finite_gradients=True,
        supplied_map_uses_only_measured_average=True,clean_supplied_address_exact=True,
        reused_reference_metric_bitwise_identical=True,models=checks))
    print('Implementation checks passed for all conditions and budgets.',flush=True)


def summarize(config):
    rows=[read(path) for path in sorted((OUT/'rows').glob('*.json'))]
    index={(r['condition'],r['budget'],r['seed'],r['test_noise']):r for r in rows}
    assert len(index)==len(CONDITIONS)*len(BUDGETS)*len(SEEDS)*len(NOISE)
    summary=[];frontiers=[]
    for condition in CONDITIONS:
        for n in BUDGETS:
            curves=[]
            for seed in SEEDS:
                curve=[]
                for level in NOISE:
                    row=index[condition,n,seed,level]
                    a=np.load(OUT/'per_task'/row['per_task_file'])['grid_sup']
                    assert a.shape==(8,512) and np.isfinite(a).all()
                    assert abs(float(a.mean())-row['mean_grid_sup'])<1e-7
                    curve.append(float(a.mean()))
                curves.append(curve)
            curves=np.array(curves)
            for j,level in enumerate(NOISE):
                summary.append(dict(condition=condition,budget=n,test_noise=level,
                    mean_error=float(curves[:,j].mean()),seed_sd=float(curves[:,j].std(ddof=1)),
                    seed_means=curves[:,j].tolist()))
            for seed,curve in [('mean',curves.mean(0)),*zip(SEEDS,curves)]:
                for eps in THRESHOLDS:
                    frontiers.append(dict(condition=condition,budget=n,seed=seed,error_threshold=eps,
                        clean_error=float(curve[0]),**crossing(NOISE,curve,eps)))
    write(OUT/'summary.json',summary);write(OUT/'frontiers.json',frontiers)
    for filename,records in [('summary.csv',summary),('frontiers.csv',frontiers)]:
        columns=list(dict.fromkeys(k for row in records for k in row))
        with (OUT/filename).open('w',newline='',encoding='utf-8') as file:
            writer=csv.DictWriter(file,fieldnames=columns);writer.writeheader();writer.writerows(records)
    write(OUT/'audit.json',dict(conditions=len(CONDITIONS),budgets=BUDGETS,seeds=SEEDS,models=60,
        new_training_runs=48,reused_models=12,measurements=len(rows),noise_levels=len(NOISE),
        source_hashes_verified=all(sha(ROOT/name)==digest for name,digest in config['source_hashes'].items()),
        evaluation_arrays_verified=len(rows)))
    print(json.dumps(read(OUT/'audit.json')),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['check','run','train','evaluate','summarize'],default='run')
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--conditions',nargs='+',choices=list(CONDITIONS),default=list(CONDITIONS))
    parser.add_argument('--budgets',nargs='+',type=int,default=BUDGETS)
    args=parser.parse_args()
    config=configuration()
    if args.mode=='check':check(config);return
    setup(config)
    if args.mode=='summarize':summarize(config);return
    import_reference(config)
    jobs=[(condition,n,seed,config) for n in args.budgets for condition in args.conditions
          if condition!='hard_value' for seed in SEEDS]
    function={'run':run_one,'train':train_one,'evaluate':evaluate_one}[args.mode]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(function,job) for job in jobs]
        for future in as_completed(futures):
            print(json.dumps(future.result()),flush=True)
    if args.mode=='run' and set(args.conditions)==set(CONDITIONS) and set(args.budgets)==set(BUDGETS):
        summarize(config)


if __name__=='__main__':
    main()
