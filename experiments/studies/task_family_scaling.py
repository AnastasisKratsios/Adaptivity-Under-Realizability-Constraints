"""Expanded task-family frontiers and a fixed spatial-coverage control.

All eleven budgets use the frozen pilot training protocol. Existing matched
adaptive agents are imported unchanged. Fixed agents use the identical decoder
and observations at the two cue peaks and equal-cell centers in [2/3, 1].
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import json
from pathlib import Path
import shutil
import time

import task_family_frontiers as pilot

ag, qb, qs = pilot.ag, pilot.qb, pilot.qs
torch, np, nn = ag.torch, ag.np, ag.nn
ROOT = Path(__file__).resolve().parent
OUT = ROOT/'task_family_scaling'
PILOT = ROOT/'task_family_frontiers'
REFERENCE = ROOT/'uniform_query_frontier_26'
BUDGETS = [3,4,5,6,8,10,12,14,16,20,26]
SEEDS = [0,1,2]
SLOTS = 26
FAMILIES = dict(simple_value='value_linear',hard_value='value',
                simple_address='address_linear',hard_address='address')
CONDITIONS = {**{c:(f,'adaptive') for c,f in FAMILIES.items()},
              **{c+'_fixed':(f,'fixed') for c,f in FAMILIES.items()}}
NOISE, THRESHOLDS = pilot.NOISE, pilot.THRESHOLDS
read, write, sha = pilot.read, pilot.write, pilot.sha
qs.SLOTS = SLOTS
qs.LEVEL = .08


def key_for(condition,n,seed):
    return f'{condition}_n{n}_seed{seed}'


class FixedLearner(qs.ScalingLearner):
    """Same initialized decoder, with a predetermined nonadaptive design."""
    def __init__(self,budget):
        super().__init__(budget,SLOTS)
        del self.query_map
        self.method = 'grid'


def make_model(condition,n,config):
    if CONDITIONS[condition][1]=='fixed':
        return FixedLearner(n)
    return qs.ScalingLearner(n,SLOTS)


def configuration():
    base=read(PILOT/'config.json')
    names=['depth','delta','steps','batch_tasks','validation_tasks','test_tasks',
           'validate_every','decoder_warmup_steps','query_pretrain_steps','repeats',
           'initialization_seed_base','training_task_seed_base',
           'training_prefix_noise_seed_base','training_extra_noise_seed_base',
           'pretrain_task_seed_base','pretrain_prefix_noise_seed_base',
           'pretrain_extra_noise_seed_base']
    config={name:base[name] for name in names}
    config.update(study='task_family_scaling',version=1,budgets=BUDGETS,seeds=SEEDS,
        conditions=CONDITIONS,history_slots=SLOTS,adaptive_parameters=17122,
        fixed_parameters=13505,decoder_parameters=13505,train_noise=.08,
        validation_noise=.08,test_noise_levels=NOISE,error_thresholds=THRESHOLDS,
        ngrid=257,pretrain_batch_tasks=128,
        protocol='All decoders: 10000 updates, fresh-task batches of 128. Adaptive query maps: 1500 preceding supervised query updates at batch 128. Both stages use noise SD 0.08.',
        fixed_design='One measurement at 0, one at 1/4, then N-2 equal-cell centers in [2/3,1]. The design never depends on observations. The decoder and its initial weights match the adaptive decoder.',
        parameter_control='Same 13505-parameter decoder in both policies; adaptive policies also train a 3617-parameter query network. No unused parameters count toward the fixed baseline.',
        checkpoint_selection='Minimum validation mean grid-maximum error at noise 0.08 over 128 tasks and four repetitions; evaluated at steps 0,1000,...,10000. A single checkpoint is frozen across test noise levels.',
        evaluation='512 common held-out tasks, eight common Gaussian repetitions, 257-point grid plus cue and moving-spike landmarks. Maximum precedes averaging. Seed means precede frontier crossings.',
        working_conjecture='With enough queries to resolve the possible spike locations, noise reduction becomes the main difficulty and performance differences caused by map complexity diminish. Fixed spatial coverage may approach adaptive sampling in this regime.',
        planned_comparisons='Report all four error thresholds and all budgets. Compare adaptive versus fixed frontiers within each family and simple versus hard maps within each policy. Retain every seed, failed threshold and nonmonotonicity; no curve fitting or outcome-driven retraining.',
        interpretation_limit='A fixed grid samples each cue only once. Residual differences can reflect cue-noise reduction as well as locating the moving spike. Similar error frontiers alone do not identify learned query placement.',
        earlier_supplied_control='The four-budget supplied-map pilot remains a separate diagnostic: its decoder failed on clean observations, so it is not used as a test of this conjecture.',
        inheritance='Reuse 33 original hard-value adaptive agents and 36 other matched pilot adaptive agents unchanged. Train the remaining 63 adaptive agents and all 132 fixed agents afresh.',
        source_hashes={name:sha(ROOT/name) for name in ['agentic.py','noise_study.py',
            'query_budget.py','query_scaling.py','query_noise_frontier.py',
            'task_family_frontiers.py','task_family_scaling.py']},
        torch=torch.__version__,numpy=np.__version__)
    return config


def setup(config):
    for name in ['models','resume','training','histories','rows','per_task','progress','checks']:
        (OUT/name).mkdir(parents=True,exist_ok=True)
    path=OUT/'config.json'
    if path.exists():
        assert read(path)==json.loads(json.dumps(config)), 'Frozen protocol changed.'
    else: write(path,config)


def pretrain(model,family,seed,config,key):
    rng,nr,er=pilot.streams('pretrain',seed,config)
    optimizer=torch.optim.Adam(model.query_map.parameters(),lr=1e-3)
    model.train()
    for step in range(config['query_pretrain_steps']):
        task,access=pilot.measured_batch(family,128,model.budget,config,rng,nr,er)
        context=model.collect(access,task.batch)
        loss=((context[:,1,0]-.25)**2).mean()+((context[:,2:,0]-task.address[:,None])**2).mean()
        assert torch.isfinite(loss)
        optimizer.zero_grad();loss.backward();optimizer.step()
        if (step+1)%500==0:
            write(OUT/'progress'/f'{key}.json',dict(stage='guidance',step=step+1,loss=float(loss.detach())))


def train_one(job):
    condition,n,seed,config=job
    family,method=CONDITIONS[condition]
    key=key_for(condition,n,seed)
    done,checkpoint=OUT/'training'/f'{key}.json',OUT/'models'/f'{key}.pt'
    if done.exists():
        record=read(done)
        assert record['checkpoint_sha256']==sha(checkpoint)
        return dict(key=key,cached=True)
    start=time.perf_counter()
    torch.manual_seed(config['initialization_seed_base']+seed)
    model=make_model(condition,n,config)
    expected=config[method+'_parameters']
    assert sum(p.numel() for p in model.parameters())==expected
    queries=list(model.query_map.parameters()) if method=='adaptive' else []
    groups=[{'params':model.decoder.parameters(),'lr':1e-3}]
    if queries:groups.append({'params':queries,'lr':3e-4})
    optimizer=torch.optim.Adam(groups)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['steps'],eta_min=3e-5)
    rng,nr,er=pilot.streams('training',seed,config)
    best_score,best_step,best_state=float('inf'),0,None
    history=[];begin=0;elapsed=0.
    resume_path=OUT/'resume'/f'{key}.pt'
    if resume_path.exists():
        state=torch.load(resume_path,map_location='cpu',weights_only=False)
        assert state['config']==config and state['condition']==condition
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        rng.set_state(state['task_rng']);nr.set_state(state['prefix_rng']);er.set_state(state['extra_rng'])
        best_score,best_step,best_state=state['best_score'],state['best_step'],state['best_state']
        history,begin,elapsed=state['history'],state['step'],state['seconds']
    elif queries:pretrain(model,family,seed,config,key)
    val,standard=qs.data(config['validation_tasks'],4,True)
    for step in range(begin,config['steps']+1):
        if step%config['validate_every']==0 or step==config['steps']:
            metrics,_,_=qb.evaluate(model,family,config,.08,val,standard,ngrid=129)
            if not history or step>history[-1]['step']:history.append(dict(step=step,**metrics))
            else:assert all(metrics[k]==history[-1][k] for k in metrics)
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
            if step==config['steps']:break
        model.train()
        task,access=pilot.measured_batch(family,config['batch_tasks'],n,config,rng,nr,er)
        context=model.collect(access,task.batch)
        assert task.calls==n
        x=ag.training_points(task,rng)
        squared=(model.reconstruct(context,x)-task.values(x).detach())**2
        loss=.5*squared.mean()+.5*squared.topk(4,dim=1).values.mean()
        assert torch.isfinite(loss)
        optimizer.zero_grad();loss.backward()
        if step<config['decoder_warmup_steps']:
            for parameter in queries:parameter.grad=None
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        optimizer.step();scheduler.step()
    torch.save(dict(state_dict=best_state,best_step=best_step,best_validation_error=best_score,
        config=config,condition=condition,family=family,method=method,budget=n,seed=seed),checkpoint)
    record=dict(condition=condition,family=family,method=method,budget=n,seed=seed,key=key,
        config=config,parameters=expected,best_step=best_step,best_validation_error=best_score,
        training_seconds=elapsed+time.perf_counter()-start,checkpoint_sha256=sha(checkpoint),
        origin='new training',joint_updates=config['steps'],guidance_updates=config['query_pretrain_steps'] if queries else 0)
    write(done,record)
    write(OUT/'progress'/f'{key}.json',dict(stage='training_complete',step=config['steps'],best_error=best_score))
    return dict(key=key,best_error=best_score,seconds=record['training_seconds'])


def import_existing(config):
    shared=['depth','delta','steps','batch_tasks','validation_tasks','test_tasks',
            'validate_every','decoder_warmup_steps','query_pretrain_steps','repeats']
    for folder in [REFERENCE,PILOT]:
        old=read(folder/'config.json')
        assert all(config[name]==old[name] for name in shared)
        for name,digest in old['source_hashes'].items():assert sha(ROOT/name)==digest,name
    records=[]
    for c in FAMILIES:
        budgets=BUDGETS if c=='hard_value' else read(PILOT/'config.json')['budgets']
        for n in budgets:
            for seed in SEEDS:
                key=key_for(c,n,seed)
                folder=REFERENCE if c=='hard_value' else PILOT
                old_key=qs.model_key(n,seed) if c=='hard_value' else key
                source=folder/'models'/f'{old_key}.pt'
                old=read(folder/'training'/f'{old_key}.json')
                digest=sha(source)
                assert old['checkpoint_sha256']==digest
                destination=OUT/'models'/f'{key}.pt'
                if destination.exists():assert sha(destination)==digest
                else:shutil.copy2(source,destination)
                shutil.copy2(folder/'histories'/f'{old_key}.json',OUT/'histories'/f'{key}.json')
                write(OUT/'training'/f'{key}.json',dict(condition=c,family=FAMILIES[c],method='adaptive',
                    budget=n,seed=seed,key=key,parameters=17122,best_step=old['best_step'],
                    best_validation_error=old['best_validation_error'],checkpoint_sha256=digest,
                    origin='unchanged matched adaptive run',source_checkpoint=source.relative_to(ROOT).as_posix(),
                    joint_updates=10000,guidance_updates=1500))
                for level in NOISE:
                    suffix=f'_test{qb.level_key(level)}'
                    row=read(folder/'rows'/f'{old_key}{suffix}.json')
                    old_array=folder/'per_task'/row['per_task_file']
                    filename=f'{key}{suffix}.npz'
                    target=OUT/'per_task'/filename
                    if not target.exists():shutil.copy2(old_array,target)
                    assert sha(old_array)==sha(target)
                    row.update(condition=c,family=FAMILIES[c],method='adaptive',per_task_file=filename,
                               origin='unchanged matched adaptive measurement')
                    write(OUT/'rows'/f'{key}{suffix}.json',row)
                records.append(dict(key=key,checkpoint_sha256=digest,measurements=len(NOISE)))
    assert len(records)==69
    write(OUT/'checks/imports.json',records)
    print(f'Imported {len(records)} adaptive agents unchanged.',flush=True)


def evaluate_one(job):
    condition,n,seed,config=job
    key=key_for(condition,n,seed);path=OUT/'models'/f'{key}.pt'
    saved=torch.load(path,map_location='cpu',weights_only=False);digest=sha(path)
    model=make_model(condition,n,config);model.load_state_dict(saved['state_dict'])
    latent,standard=qs.data(config['test_tasks'],config['repeats'])
    count=0
    for level in NOISE:
        row_key=f'{key}_test{qb.level_key(level)}';done=OUT/'rows'/f'{row_key}.json'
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
    return dict(training=train_one(job),evaluation=evaluate_one(job))


def check(config):
    OUT.joinpath('checks').mkdir(parents=True,exist_ok=True)
    latent,standard=qs.data(16,2)
    checks=[]
    for n in BUDGETS:
        torch.manual_seed(4200);adaptive=make_model('simple_value',n,config)
        torch.manual_seed(4200);fixed=make_model('simple_value_fixed',n,config)
        assert all(torch.equal(v,fixed.decoder.state_dict()[k]) for k,v in adaptive.decoder.state_dict().items())
        for c in CONDITIONS:
            torch.manual_seed(918);model=make_model(c,n,config)
            family,method=CONDITIONS[c]
            if method=='adaptive':nn.init.normal_(model.query_map[-1].weight,std=.02)
            task=ag.Tasks(family,latent[:4],config['depth'],config['delta'])
            noise=.08*standard[0,:4,:n]
            access=qb.NoisyAccess(task,noise);context=model.collect(access,4)
            locations,responses=access.trace()
            assert task.calls==n and torch.allclose(responses,task.values(locations)+noise,atol=1e-6)
            assert context.shape==(4,n,2) and model.features(context).shape==(4,78)
            changed=noise.clone();changed[:,-1]+=.25
            other=ag.Tasks(family,latent[:4],config['depth'],config['delta'])
            alternative=model.collect(qb.NoisyAccess(other,changed),4)
            assert torch.equal(locations,alternative[:,:,0])
            if method=='fixed':
                assert torch.equal(locations,qb.reference_grid(n).expand(4,-1))
                other=ag.Tasks(family,latent[:4],config['depth'],config['delta'])
                alternative=model.collect(qb.NoisyAccess(other,noise+1),4)
                assert torch.equal(locations,alternative[:,:,0])
            x=ag.training_points(task,torch.Generator().manual_seed(117))
            loss=(model.reconstruct(context,x)-task.values(x).detach()).square().mean()
            loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            count=sum(p.numel() for p in model.parameters())
            assert count==config[method+'_parameters']
            checks.append(dict(condition=c,budget=n,parameters=count))
    for c,n,seed,folder,old_key in [('hard_value',3,0,REFERENCE,qs.model_key(3,0)),
                                  ('simple_address',26,0,PILOT,key_for('simple_address',26,0))]:
        model=make_model(c,n,config)
        saved=torch.load(folder/'models'/f'{old_key}.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(saved['state_dict'])
        z,normal=qs.data(512,8)
        _,arrays,_=qb.evaluate(model,CONDITIONS[c][0],config,.08,z,normal)
        reference=np.load(folder/'per_task'/f'{old_key}_test0p08.npz')['grid_sup']
        assert np.array_equal(arrays['grid_sup'],reference)
    write(OUT/'checks/implementation.json',dict(exact_query_counts=True,causal_queries=True,
        fixed_locations_independent_of_every_response=True,matched_initial_decoder_weights=True,
        finite_gradients=True,reused_evaluations_bitwise_identical=True,models=checks))
    print('All 88 architecture/budget checks passed; inherited evaluation replays are exact.',flush=True)


def summarize(config):
    rows=[read(path) for path in sorted((OUT/'rows').glob('*.json'))]
    index={(r['condition'],r['budget'],r['seed'],r['test_noise']):r for r in rows}
    assert len(index)==len(rows)==len(CONDITIONS)*len(BUDGETS)*len(SEEDS)*len(NOISE)
    summary=[];frontiers=[]
    for c in CONDITIONS:
        for n in BUDGETS:
            curves=[]
            for seed in SEEDS:
                curve=[]
                for level in NOISE:
                    row=index[c,n,seed,level]
                    a=np.load(OUT/'per_task'/row['per_task_file'])['grid_sup']
                    assert a.shape==(8,512) and np.isfinite(a).all()
                    assert abs(float(a.mean())-row['mean_grid_sup'])<1e-7
                    curve.append(float(a.mean()))
                curves.append(curve)
            curves=np.array(curves)
            for j,level in enumerate(NOISE):
                summary.append(dict(condition=c,budget=n,test_noise=level,
                    mean_error=float(curves[:,j].mean()),seed_sd=float(curves[:,j].std(ddof=1)),
                    seed_means=curves[:,j].tolist()))
            for seed,curve in [('mean',curves.mean(0)),*zip(SEEDS,curves)]:
                for eps in THRESHOLDS:
                    frontiers.append(dict(condition=c,budget=n,seed=seed,error_threshold=eps,
                        clean_error=float(curve[0]),**pilot.crossing(NOISE,curve,eps)))
    write(OUT/'summary.json',summary);write(OUT/'frontiers.json',frontiers)
    for filename,records in [('summary.csv',summary),('frontiers.csv',frontiers)]:
        columns=list(dict.fromkeys(k for row in records for k in row))
        with (OUT/filename).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(records)
    trained=[read(p) for p in (OUT/'training').glob('*.json')]
    write(OUT/'audit.json',dict(conditions=len(CONDITIONS),budgets=BUDGETS,seeds=SEEDS,
        models=len(trained),new_training_runs=sum(r['origin']=='new training' for r in trained),
        reused_models=sum(r['origin']!='new training' for r in trained),measurements=len(rows),
        noise_levels=len(NOISE),source_hashes_verified=all(sha(ROOT/name)==digest for name,digest in config['source_hashes'].items()),
        evaluation_arrays_verified=len(rows)))
    print(json.dumps(read(OUT/'audit.json')),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['check','import','run','train','evaluate','summarize'],default='run')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--conditions',nargs='+',choices=list(CONDITIONS),default=list(CONDITIONS))
    parser.add_argument('--budgets',nargs='+',type=int,default=BUDGETS)
    args=parser.parse_args();config=configuration()
    if args.mode=='check':check(config);return
    setup(config)
    if args.mode=='summarize':summarize(config);return
    import_existing(config)
    if args.mode=='import':return
    # The fixed controls at the original pilot budgets finish first; this order
    # changes no random stream, checkpoint rule, or final comparison.
    order=[3,6,14,26]+[n for n in BUDGETS if n not in [3,6,14,26]]
    conditions=[c for c in CONDITIONS if c.endswith('_fixed')]+list(FAMILIES)
    jobs=[(c,n,s,config) for n in order if n in args.budgets for c in conditions if c in args.conditions for s in SEEDS]
    function={'run':run_one,'train':train_one,'evaluate':evaluate_one}[args.mode]
    jobs=[j for j in jobs if not (OUT/'rows'/f'{key_for(*j[:3])}_test0p3.json').exists()] if args.mode=='run' else jobs
    print(f'Processing {len(jobs)} jobs with {args.workers} workers.',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(function,job) for job in jobs]):
            print(json.dumps(future.result()),flush=True)
    if args.mode=='run' and set(args.conditions)==set(CONDITIONS) and set(args.budgets)==set(BUDGETS):summarize(config)


if __name__=='__main__':main()
