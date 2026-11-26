"""One training protocol for the full 3--20 query frontier.

All thirty agents train afresh: 20 history slots, batch 128, 1,500 guidance
updates, 10,000 joint updates, and observation noise SD 0.08 in both stages.
Each selected checkpoint is evaluated at all 63 test noise levels. Earlier
studies are read only. Run with --mode run --workers 6, then --mode audit.
"""
from __future__ import annotations

import argparse
import json
import query_scaling as qs

ROOT = qs.ROOT
OUT = ROOT/'uniform_query_frontier'
BUDGETS = [3,4,5,6,8,10,12,14,16,20]
SEEDS = [0,1,2]
SLOTS = 20
PARAMETERS = 15394
_BaseLearner = qs.ScalingLearner


class Learner(_BaseLearner):
    def __init__(self, budget, slots=SLOTS):
        super().__init__(budget,slots)


def configure():
    qs.OUT = OUT
    qs.BUDGETS = BUDGETS
    qs.SLOTS = SLOTS
    qs.LEVEL = .08
    qs.ScalingLearner = Learner


def setup():
    configure()
    config = qs.read(ROOT/'query_scaling/config.json')
    config.update(study='uniform_training_full_query_frontier',version=1,
        delta=.04,budgets=BUDGETS,seeds=SEEDS,max_queries=SLOTS,
        parameters=PARAMETERS,batch_tasks=128,steps=10000,
        query_pretrain_steps=1500,pretrain_batch_tasks=128,
        pretrain_task_presentations=192000,joint_task_presentations=1280000,
        pretrain_noise=.08,joint_noise=.08,selection_noise=.08,
        continuation_steps=0,
        primary_schedule='All runs: 1500 guidance updates at batch 128, then 10000 joint updates at batch 128; cosine decay over all 10000 joint updates to 3e-5.',
        continuation_schedule='No continuation or inherited checkpoints. All thirty agents train afresh.',
        architecture_control='One 20-slot network with 15394 parameters for every query budget.',
        training_data='Fresh tasks and Gaussian noise at every update. Within each seed, all query budgets use the same latent-task, spatial-target, and prefix-noise streams.',
        evaluation='One validation-selected checkpoint per budget and seed, frozen across all 63 test noise levels.',
        torch=qs.torch.__version__,numpy=qs.np.__version__,
        source_hashes={name:qs.sha(ROOT/name) for name in
            ['agentic.py','noise_study.py','query_budget.py','training_noise.py',
             'query_noise_frontier.py','query_scaling.py','uniform_query_frontier.py']})
    for name in ['models','resume','histories','training','rows','per_task','progress','checks','examples']:
        (OUT/name).mkdir(parents=True,exist_ok=True)
    path = OUT/'config.json'
    if path.exists():
        assert qs.read(path)==config,'Protocol changed; use a new output directory.'
    else:
        qs.write(path,config)
    return config


def check(config):
    configure()
    qs.check(config)
    # Check that changing the query budget changes neither trainable initial
    # weights nor the tasks, target locations, or shared observation noise.
    checks=[]
    for seed in SEEDS:
        states=[];draws=[]
        for n in BUDGETS:
            qs.torch.manual_seed(config['initialization_seed_base']+seed)
            model=Learner(n)
            states.append({name:p.detach().clone() for name,p in model.named_parameters()})
            rng=qs.torch.Generator().manual_seed(config['training_task_seed_base']+seed)
            nr=qs.torch.Generator().manual_seed(config['training_prefix_noise_seed_base']+seed)
            er=qs.torch.Generator().manual_seed(config['training_extra_noise_seed_base']+seed)
            samples=[]
            for _ in range(4):
                latent=qs.torch.rand(128,3,generator=rng)
                task=qs.ag.Tasks('value',latent,config['depth'],config['delta'])
                noise=qs.training_noise(128,n,nr,er)
                x=qs.ag.training_points(task,rng)
                samples.append((latent,x,noise[:,:3]))
            draws.append(samples)
        assert all(all(qs.torch.equal(state[k],states[0][k]) for k in state) for state in states)
        assert all(all(qs.torch.equal(a,b) for sample,ref in zip(samples,draws[0])
                       for a,b in zip(sample,ref)) for samples in draws)
        checks.append(dict(seed=seed,identical_trainable_initialization=True,
                           paired_first_four_training_batches=True))
    qs.write(OUT/'checks/uniform_protocol.json',dict(
        parameters_at_every_budget=PARAMETERS,history_slots=SLOTS,
        query_budgets=BUDGETS,training_seeds=SEEDS,training_batch=128,
        guidance_updates=1500,joint_updates=10000,joint_tasks_per_run=1280000,
        guidance_tasks_per_run=192000,train_noise=.08,selection_noise=.08,
        paired_stream_checks=checks,all_runs_from_scratch=True,
        checkpoints_selected_without_test_data=True))


def train_one(job):
    configure()
    return qs.train_one(job)


def evaluate_one(job):
    configure()
    return qs.evaluate_one(job)


def summarize():
    configure()
    qs.summarize()
    config=qs.read(OUT/'config.json')
    training=[qs.read(p) for p in sorted((OUT/'training').glob('*.json'))]
    assert len(training)==30
    assert {(r['budget'],r['seed']) for r in training}=={(n,s) for n in BUDGETS for s in SEEDS}
    assert all(r['config']==config and r['stage']=='primary' for r in training)
    for r in training:
        history=qs.read(OUT/'histories'/f'{r["key"]}.json')
        assert [h['step'] for h in history]==list(range(0,10001,1000))
        resume=qs.torch.load(OUT/'resume'/f'{r["key"]}.pt',map_location='cpu',weights_only=False)
        assert resume['config']==config and resume['step']==10000
    audit=qs.read(OUT/'audit.json')
    audit.update(all_training_configs_identical=True,all_training_runs_finished_10000=True,
                 guidance_updates_per_run=1500,joint_tasks_per_run=1280000,
                 training_batch_at_every_budget=128,training_noise_at_every_budget=.08,
                 all_runs_from_scratch=True,no_historical_points_in_frontier=True)
    qs.write(OUT/'audit.json',audit)


def resolution_one(job):
    n,seed=job
    configure()
    config=qs.read(OUT/'config.json')
    key=qs.model_key(n,seed)
    saved=qs.torch.load(OUT/'models'/f'{key}.pt',map_location='cpu',weights_only=False)
    model=Learner(n);model.load_state_dict(saved['state_dict'])
    latent,standard=qs.data(128,4)
    records=[]
    for eta in [0.,.08,.16]:
        coarse,arrays,_=qs.qb.evaluate(model,'value',config,eta,latent,standard,ngrid=257)
        fine,extra,_=qs.qb.evaluate(model,'value',config,eta,latent,standard,ngrid=1025)
        assert qs.np.min(extra['grid_sup']-arrays['grid_sup'])>=-2e-6
        assert all(qs.np.array_equal(arrays[k],extra[k]) for k in qs.METRICS_SAVED[1:])
        records.append(dict(budget=n,seed=seed,test_noise=eta,
            mean_error_257=coarse['mean_grid_sup'],mean_error_1025=fine['mean_grid_sup'],
            mean_increase=fine['mean_grid_sup']-coarse['mean_grid_sup']))
    qs.write(OUT/'checks'/f'{key}_resolution.json',records)
    return dict(resolution_checked=key)


def audit(workers):
    configure()
    qs.audit_replay()
    qs.pool_run(resolution_one,[(n,s) for n in BUDGETS for s in SEEDS],workers)
    records=[r for p in sorted((OUT/'checks').glob('*_resolution.json')) for r in qs.read(p)]
    assert len(records)==90
    qs.write(OUT/'resolution_audit.json',dict(tasks=128,repeats=4,conditions=len(records),
        records=records,maximum_mean_increase=max(r['mean_increase'] for r in records)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['check','run','train','evaluate','summarize','audit'],default='run')
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    config=setup()
    if args.mode=='check':check(config);return
    if args.mode=='summarize':summarize();return
    if args.mode=='audit':audit(args.workers);return
    jobs=[(n,s,'primary',config) for n in BUDGETS for s in SEEDS]
    if args.mode in ['run','train']:qs.pool_run(train_one,jobs,args.workers)
    if args.mode in ['run','evaluate']:qs.pool_run(evaluate_one,jobs,args.workers);summarize()


if __name__=='__main__':main()
