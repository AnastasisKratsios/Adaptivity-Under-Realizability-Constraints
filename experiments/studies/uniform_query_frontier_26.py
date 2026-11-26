"""Matched 20/26-query pilot, followed conditionally by the uniform 3--26 frontier.

The same frozen protocol covers both phases. Pilot models are retained in
the full study, so completing the frontier requires only the other 27 runs.
No earlier study is modified. Run --mode check, then --mode run --scope pilot.
"""
from __future__ import annotations

import argparse
import shutil
import uniform_query_frontier as previous

qs = previous.qs
ROOT = qs.ROOT
OUT = ROOT/'uniform_query_frontier_26'
BUDGETS = [3,4,5,6,8,10,12,14,16,20,26]
PILOT = [20,26]
SEEDS = [0,1,2]
SLOTS = 26
PARAMETERS = 17122
_BaseLearner = previous._BaseLearner


class Learner(_BaseLearner):
    def __init__(self,budget,slots=SLOTS):
        super().__init__(budget,slots)


def configure(budgets=None):
    qs.OUT = OUT
    qs.BUDGETS = BUDGETS if budgets is None else budgets
    qs.SLOTS = SLOTS
    qs.LEVEL = .08
    qs.ScalingLearner = Learner


def setup():
    configure()
    config = qs.read(ROOT/'uniform_query_frontier/config.json')
    config.update(study='uniform_query_frontier_26',version=1,
        budgets=BUDGETS,max_queries=SLOTS,parameters=PARAMETERS,
        continuation_schedule='No continuation or inherited checkpoints. Every agent trains afresh; pilot checkpoints are reused unchanged if the full study proceeds.',
        architecture_control='One 26-slot network with 17122 parameters for every query budget.',
        training_data='Fresh tasks and Gaussian noise at every update. Within each seed, all query budgets share initial trainable weights, latent tasks, spatial targets, and 26-slot noise streams. The first 14 noise draws retain the earlier-study streams.',
        pilot_budgets=PILOT,
        pilot_success_rule='All four first-crossing noise tolerances of the mean error increase from 20 to 26 queries, and at least two of the three individual seeds improve at each threshold. All crossings must be bracketed. No seed is dropped or retried.',
        extension_scope='If the pilot passes, complete all 11 budgets under this unchanged protocol. The pilot contributes six models and 27 additional models complete the frontier.',
        torch=qs.torch.__version__,numpy=qs.np.__version__,
        source_hashes={name:qs.sha(ROOT/name) for name in
            ['agentic.py','noise_study.py','query_budget.py','training_noise.py',
             'query_noise_frontier.py','query_scaling.py','uniform_query_frontier.py',
             'uniform_query_frontier_26.py']})
    for name in ['models','resume','histories','training','rows','per_task','progress','checks','examples','pilot']:
        (OUT/name).mkdir(parents=True,exist_ok=True)
    path = OUT/'config.json'
    if path.exists():
        assert qs.read(path)==config,'Protocol changed; use a new output directory.'
    else:
        qs.write(path,config)
    manifest = OUT/'previous_artifacts_before.json'
    if not manifest.exists():
        paths = sorted((ROOT/'uniform_query_frontier').rglob('*'))
        paths += [ROOT/'uniform_query_frontier.py',ROOT/'uniform_query_frontier_report.py',
                  ROOT/'uniform_query_frontier_handoff.zip',
                  ROOT/'three_experiments/three_experiments.pdf']
        qs.write(manifest,{p.relative_to(ROOT).as_posix():qs.sha(p) for p in paths if p.is_file()})
    return config


def check(config):
    configure()
    qs.check(config)
    records=[]
    for seed in SEEDS:
        reference=None
        for n in BUDGETS:
            qs.torch.manual_seed(config['initialization_seed_base']+seed)
            model=Learner(n)
            state={name:p.detach().clone() for name,p in model.named_parameters()}
            if reference is None:reference=state
            assert all(qs.torch.equal(p,reference[name]) for name,p in state.items())
        for stage in ['pretrain','training']:
            samples=[]
            for n in PILOT:
                rng=qs.torch.Generator().manual_seed(config[f'{stage}_task_seed_base']+seed)
                nr=qs.torch.Generator().manual_seed(config[f'{stage}_prefix_noise_seed_base']+seed)
                er=qs.torch.Generator().manual_seed(config[f'{stage}_extra_noise_seed_base']+seed)
                batches=[]
                for _ in range(4):
                    latent=qs.torch.rand(128,3,generator=rng)
                    task=qs.ag.Tasks('value',latent,config['depth'],config['delta'])
                    noise=qs.training_noise(128,n,nr,er)
                    x=qs.ag.training_points(task,rng)
                    batches.append((latent,x,noise[:,:20]))
                samples.append(batches)
            assert all(qs.torch.equal(a,b) for batch,ref in zip(*samples) for a,b in zip(batch,ref))
        records.append(dict(seed=seed,identical_initial_weights_all_budgets=True,
            paired_guidance_and_joint_tasks_targets_and_first_20_noises=True))
    qs.write(OUT/'checks/uniform_protocol.json',dict(history_slots=SLOTS,
        parameters_at_every_budget=PARAMETERS,budgets=BUDGETS,seeds=SEEDS,
        batch=128,guidance_updates=1500,joint_updates=10000,train_noise=.08,
        paired_stream_checks=records,all_runs_from_scratch=True,
        checkpoints_selected_without_test_data=True))


def train_one(job):
    configure()
    return qs.train_one(job)


def evaluate_one(job):
    configure()
    # Use the established evaluation engine; do not perform any new analysis
    # of its auxiliary query-location diagnostics.
    return qs.evaluate_one(job)


def summarize(budgets):
    configure(budgets)
    qs.summarize()
    config=qs.read(OUT/'config.json')
    training=[qs.read(p) for p in sorted((OUT/'training').glob('*.json'))]
    assert {(r['budget'],r['seed']) for r in training}=={(n,s) for n in budgets for s in SEEDS}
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


def pilot_decision():
    rows=qs.read(OUT/'frontiers.json')
    def one(n,seed,eps):
        selected=[r for r in rows if r['budget']==n and r['seed']==seed and r['error_threshold']==eps]
        assert len(selected)==1
        return selected[0]
    records=[]
    for eps in qs.THRESHOLDS:
        pairs=[(one(20,s,eps),one(26,s,eps)) for s in ['mean',*SEEDS]]
        bracketed=all(r['status']=='bracketed' for pair in pairs for r in pair)
        gains=[b['noise']-a['noise'] if a['noise'] is not None and b['noise'] is not None else None for a,b in pairs]
        records.append(dict(error_threshold=eps,tolerance_20=pairs[0][0]['noise'],
            tolerance_26=pairs[0][1]['noise'],mean_gain=gains[0],seed_gains=gains[1:],
            all_bracketed=bracketed,pass_threshold=bracketed and gains[0]>0 and sum(g>0 for g in gains[1:])>=2))
    decision=dict(rule=qs.read(OUT/'config.json')['pilot_success_rule'],
                  passed=all(r['pass_threshold'] for r in records),thresholds=records)
    qs.write(OUT/'pilot/decision.json',decision)
    for name in ['summary','frontiers','convergence','query_requirements','scaling_diagnostics','results','audit']:
        for ext in ['json','csv']:
            path=OUT/f'{name}.{ext}'
            if path.exists():shutil.copyfile(path,OUT/'pilot'/path.name)
    print(qs.json.dumps(decision),flush=True)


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
        records.append(dict(budget=n,seed=seed,test_noise=eta,
            mean_error_257=coarse['mean_grid_sup'],mean_error_1025=fine['mean_grid_sup'],
            mean_increase=fine['mean_grid_sup']-coarse['mean_grid_sup']))
    qs.write(OUT/'checks'/f'{key}_resolution.json',records)
    return dict(resolution_checked=key)


def audit(budgets,workers):
    configure(budgets)
    qs.audit_replay()
    qs.pool_run(resolution_one,[(n,s) for n in budgets for s in SEEDS],workers)
    records=[r for p in sorted((OUT/'checks').glob('*_resolution.json')) for r in qs.read(p)]
    assert len(records)==len(budgets)*len(SEEDS)*3
    qs.write(OUT/'resolution_audit.json',dict(tasks=128,repeats=4,conditions=len(records),
        records=records,maximum_mean_increase=max(r['mean_increase'] for r in records)))
    previous_hashes=qs.read(OUT/'previous_artifacts_before.json')
    assert all(qs.sha(ROOT/name)==digest for name,digest in previous_hashes.items())
    qs.write(OUT/'checks/previous_artifacts.json',dict(files_unchanged=len(previous_hashes)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['check','run','train','evaluate','summarize','audit'],default='run')
    parser.add_argument('--scope',choices=['pilot','full'],default='pilot')
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    config=setup()
    budgets=PILOT if args.scope=='pilot' else BUDGETS
    if args.mode=='check':check(config);return
    if args.mode=='audit':audit(budgets,args.workers);return
    if args.mode=='summarize':
        summarize(budgets)
        if args.scope=='pilot':pilot_decision()
        return
    if args.scope=='full':assert qs.read(OUT/'pilot/decision.json')['passed'],'Pilot did not pass.'
    jobs=[(n,s,'primary',config) for n in budgets for s in SEEDS]
    if args.mode in ['run','train']:qs.pool_run(train_one,jobs,args.workers)
    if args.mode in ['run','evaluate']:
        qs.pool_run(evaluate_one,jobs,args.workers)
        summarize(budgets)
        if args.scope=='pilot':pilot_decision()


if __name__=='__main__':main()
