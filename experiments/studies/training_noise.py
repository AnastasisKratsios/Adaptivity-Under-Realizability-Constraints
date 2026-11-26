"""Separate pretraining, joint-training, and test noise at fixed query budgets.

Existing 14-slot checkpoints are read only. New stage controls and all cross-noise
measurements live in training_noise_study/. Run --help for reproducible stages.
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import query_budget as qb
from query_budget import (ROOT, BudgetLearner, NoisyAccess, Tasks, data, evaluate,
                          pretrain, training_points, torch, np, json, copy, time,
                          argparse, csv, level_key, write_json)

OUT = ROOT / 'training_noise_study'
SOURCE = ROOT / 'query_budget_extended'
TRAIN_LEVELS = [0., .02, .08]
TEST_LEVELS = [0., .001, .0025, .005, .01, .02, .04, .08, .16]
STAGE_PAIRS = [(0., 0.), (.02, .02), (.08, .08),
               (0., .02), (.02, 0.), (0., .08), (.08, 0.)]
VERSION = 1


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup():
    config = json.loads((SOURCE / 'config.json').read_text())
    for field in ['matched_repetition_controls', 'completed_main_models',
                  'completed_matched_repetition_models', 'frozen_measurements',
                  'reused_frozen_measurements']:
        config.pop(field, None)
    config.update(study_version=VERSION, stage_pairs=STAGE_PAIRS,
                  test_noise_levels=TEST_LEVELS,
                  selection_noise='joint_training_noise',
                  source_hashes={name: sha256(ROOT/name) for name in
                      ['agentic.py', 'noise_study.py', 'query_budget.py']})
    config = json.loads(json.dumps(config))
    for directory in ['models', 'training', 'histories', 'rows', 'per_task',
                      'examples', 'figures', 'diagnostics']:
        (OUT/directory).mkdir(parents=True, exist_ok=True)
    path = OUT/'config.json'
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(config)), \
            'Protocol changed: use a different output directory.'
    else:
        write_json(path, config)
    return config


def model_key(spec):
    p = 'none' if spec['pretrain_noise'] is None else level_key(spec['pretrain_noise'])
    return (f"{spec['family']}_{spec['method']}_n{spec['budget']}_seed{spec['seed']}"
            f"_pre{p}_joint{level_key(spec['joint_noise'])}")


def canonical_spec(spec):
    result=dict(spec)
    result['checkpoint']=result['checkpoint'].replace('\\','/')
    return result


def specifications(config):
    specs = []
    for family in config['families']:
        for budget in config['budgets']:
            for seed in config['seeds']:
                for method in config['methods']:
                    pairs = STAGE_PAIRS if method == 'guided' else [(None,t) for t in TRAIN_LEVELS]
                    for p,t in pairs:
                        reused = method != 'guided' or p == t
                        old_key = f'{family}_{method}_n{budget}_seed{seed}_noise{level_key(t)}'
                        spec = dict(family=family, method=method, budget=budget,
                                    seed=seed, pretrain_noise=p, joint_noise=t,
                                    reused=reused)
                        spec['checkpoint'] = (SOURCE/'models'/f'{old_key}.pt' if reused else
                                                OUT/'models'/f'{model_key(spec)}.pt').relative_to(ROOT).as_posix()
                        specs.append(spec)
    return specs


def load_model(spec):
    path = ROOT/spec['checkpoint'].replace('\\','/')
    saved = torch.load(path, map_location='cpu', weights_only=False)
    for field in ['family', 'method', 'budget', 'seed']:
        assert saved[field] == spec[field]
    if spec['reused']:
        assert saved['noise_std'] == spec['joint_noise']
    else:
        assert canonical_spec(saved['spec']) == canonical_spec(spec)
    model = BudgetLearner(spec['method'], spec['budget'])
    model.load_state_dict(saved['state_dict'])
    return model, saved


def train_one(job):
    spec, config = job
    key = model_key(spec)
    done = OUT/'training'/f'{key}.json'
    if done.exists():
        record = json.loads(done.read_text())
        assert canonical_spec(record['spec']) == canonical_spec(spec) and record['config'] == config
        assert sha256(ROOT/spec['checkpoint']) == record['checkpoint_sha256']
        return key + ' cached'
    assert not spec['reused'] and spec['method'] == 'guided'
    family, budget, seed = spec['family'], spec['budget'], spec['seed']
    level = spec['joint_noise']
    torch.manual_seed(4200+seed)
    model = BudgetLearner('guided', budget)
    started = time.perf_counter()
    pretrain(model, family, spec['pretrain_noise'], seed, config)
    tasks_rng = torch.Generator().manual_seed(60000+seed)
    noise_rng = torch.Generator().manual_seed(98000+seed)
    validation, validation_noise = data(config['validation_tasks'], 4, True)
    query_params = list(model.query_map.parameters())
    optimizer = torch.optim.Adam([
        {'params': model.decoder.parameters(), 'lr': 1e-3},
        {'params': query_params, 'lr': 3e-4}])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config['steps'], eta_min=3e-5)
    best_score, best_step, best_state = float('inf'), 0, None
    history = []
    for step in range(config['steps']+1):
        if step % config['validate_every'] == 0 or step == config['steps']:
            metrics, _, _ = evaluate(model, family, config, level, validation,
                                      validation_noise, ngrid=129)
            history.append(dict(step=step, **metrics))
            if metrics['mean_grid_sup'] < best_score:
                best_score, best_step = metrics['mean_grid_sup'], step
                best_state = copy.deepcopy(model.state_dict())
            if step == config['steps']:
                break
        model.train()
        task = Tasks(family, torch.rand(config['batch_tasks'], 3, generator=tasks_rng),
                     config['depth'], config['delta'])
        errors = torch.randn(config['batch_tasks'], qb.MAX_QUERIES,
                             generator=noise_rng)[:, :budget]*level
        context = model.collect(NoisyAccess(task, errors), task.batch)
        assert task.calls == budget
        x = training_points(task, tasks_rng)
        squared = (model.reconstruct(context, x)-task.values(x).detach())**2
        loss = .5*squared.mean()+.5*squared.topk(4, dim=1).values.mean()
        optimizer.zero_grad()
        loss.backward()
        if step < config['decoder_warmup_steps']:
            for p in query_params:
                p.grad = None
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        optimizer.step()
        scheduler.step()
    checkpoint = ROOT/spec['checkpoint']
    torch.save(dict(state_dict=best_state, spec=spec, config=config,
                    family=family, method='guided', budget=budget, seed=seed), checkpoint)
    write_json(OUT/'histories'/f'{key}.json', history)
    write_json(done, dict(spec=spec, config=config, best_step=best_step,
                         best_validation_error=best_score,
                         training_seconds=time.perf_counter()-started,
                         checkpoint_sha256=sha256(checkpoint)))
    return f'{key}: validation={best_score:.4f}, best step={best_step}, {time.perf_counter()-started:.0f}s'


def evaluate_one(job):
    spec, config = job
    model, saved = load_model(spec)
    assert saved['config']['steps'] == config['steps']
    assert saved['config']['max_queries'] == qb.MAX_QUERIES
    for field in ['depth', 'delta', 'query_pretrain_steps', 'batch_tasks',
                  'decoder_warmup_steps', 'validation_tasks', 'validate_every']:
        assert saved['config'][field] == config[field]
    latent, standard = data(config['test_tasks'], config['repeats'])
    digest = sha256(ROOT/spec['checkpoint'])
    completed = 0
    for level in TEST_LEVELS:
        key = f'{model_key(spec)}_test{level_key(level)}'
        path = OUT/'rows'/f'{key}.json'
        if path.exists():
            row = json.loads(path.read_text())
            assert row['checkpoint_sha256'] == digest
            assert row['test_noise'] == level
            assert row['config_version'] == VERSION
            continue
        means, arrays, examples = evaluate(model, spec['family'], config, level,
                                            latent, standard, keep_traces=True)
        np.savez_compressed(OUT/'per_task'/f'{key}.npz', **arrays)
        write_json(OUT/'examples'/f'{key}.json', examples)
        row = dict(**spec, test_noise=level, checkpoint_sha256=digest,
                   config_version=VERSION, tasks=len(latent), repeats=len(standard),
                   parameters=sum(p.numel() for p in model.parameters()),
                   per_task_file=f'{key}.npz', **means)
        write_json(path, row)
        completed += 1
    return f'{model_key(spec)}: {completed} test noise levels evaluated'


def summarize():
    rows = [json.loads(p.read_text()) for p in sorted((OUT/'rows').glob('*.json'))]
    write_json(OUT/'results.json', rows)
    if not rows:
        return
    with (OUT/'results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fields = ['family','method','budget','pretrain_noise','joint_noise','test_noise']
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[f] for f in fields), []).append(row)
    summary = []
    for key, rr in groups.items():
        seeds = sorted(r['seed'] for r in rr)
        assert len(set(seeds)) == len(seeds)
        result = dict(zip(fields, key), seeds=seeds)
        for metric in qb.METRICS:
            values = [r[f'mean_{metric}'] for r in sorted(rr, key=lambda r:r['seed'])]
            result[f'mean_{metric}'] = float(np.mean(values))
            result[f'seed_sd_{metric}'] = float(np.std(values, ddof=1)) if len(values)>1 else 0.
            if metric in ['grid_sup','any_moving_hit']:
                result[f'seed_means_{metric}'] = values
        summary.append(result)
    write_json(OUT/'summary.json', summary)
    print(f'{len(rows)} measurements; {len(summary)} groups', flush=True)


def inspect_one(job):
    spec, config = job
    path = OUT/'diagnostics'/f'{model_key(spec)}.json'
    digest = sha256(ROOT/spec['checkpoint'])
    if path.exists():
        assert json.loads(path.read_text())['checkpoint_sha256'] == digest
        return model_key(spec) + ' diagnostics cached'
    model,_ = load_model(spec)
    latent, standard = data(config['test_tasks'], config['repeats'])
    z = latent.repeat(config['repeats'],1)
    records=[]
    model.eval()
    for level in [0., .02, .08]:
        errors = level*standard[:,:,:model.budget].reshape(-1,model.budget)
        xx,yy,aa=[],[],[]
        with torch.no_grad():
            for start in range(0,len(z),32):
                task=Tasks(spec['family'],z[start:start+32],config['depth'],config['delta'])
                access=NoisyAccess(task,errors[start:start+32])
                model.collect(access,task.batch)
                locations,responses=access.trace()
                xx.append(locations.numpy()); yy.append(responses.numpy())
                aa.append(task.address.numpy())
        locations,responses,address=map(np.concatenate,[xx,yy,aa])
        hits=np.abs(locations-address[:,None])<config['delta']
        first=hits[:,:3].any(1)
        later=hits[:,3:].any(1)
        rescued=(~first)&later
        hist=np.stack([np.histogram(locations[:,i],bins=np.linspace(0,1,26))[0]
                       for i in range(model.budget)])
        records.append(dict(test_noise=level,rollouts=len(z),
            stage_hit_rates=hits.mean(0).tolist(),any_hit_rate=float(hits.any(1).mean()),
            first_three_misses=int((~first).sum()),later_rescues=int(rescued.sum()),
            conditional_rescue_rate=float(rescued.sum()/(~first).sum()) if (~first).any() else None,
            mean_min_distance=float(np.abs(locations-address[:,None]).min(1).mean()),
            query_location_histograms=hist.tolist(),
            examples=[dict(address=float(address[i]),locations=locations[i].tolist(),
                           responses=responses[i].tolist()) for i in range(12)]))
    write_json(path,dict(spec=spec,checkpoint_sha256=digest,records=records))
    return model_key(spec)+' query diagnostics'


def checks(config):
    # Check stage separation without spending a full training run. Pretraining
    # affects Q but leaves F bitwise unchanged; matched noise agrees with source.
    spec = next(s for s in specifications(config) if s['reused'] and
                s['family']=='value' and s['method']=='guided' and
                s['budget']==4 and s['seed']==0 and s['joint_noise']==.02)
    model,_ = load_model(spec)
    latent, standard = data(config['test_tasks'],config['repeats'])
    means, arrays, _ = evaluate(model,'value',config,.02,latent,standard)
    oldkey = 'trained_value_guided_n4_seed0_noise0p02_free'
    old = json.loads((SOURCE/'rows'/f'{oldkey}.json').read_text())
    with np.load(SOURCE/'per_task'/f'{oldkey}.npz') as original:
        assert all(np.array_equal(arrays[m],original[m]) for m in qb.METRICS)
    assert means['mean_grid_sup'] == old['mean_grid_sup']
    test_config = dict(config, query_pretrain_steps=5)
    torch.manual_seed(4200)
    clean = BudgetLearner('guided',4)
    noisy = copy.deepcopy(clean)
    initial_decoder = copy.deepcopy(clean.decoder.state_dict())
    pretrain(clean,'value',0.,0,test_config)
    pretrain(noisy,'value',.08,0,test_config)
    assert all(torch.equal(v,clean.decoder.state_dict()[k]) and
               torch.equal(v,noisy.decoder.state_dict()[k]) for k,v in initial_decoder.items())
    assert any(not torch.equal(v,noisy.query_map.state_dict()[k])
               for k,v in clean.query_map.state_dict().items())
    write_json(OUT/'checks.json',dict(reused_full_rollouts_bitwise_equal=True,
        pretraining_leaves_decoder_unchanged=True, pretraining_noise_changes_query_weights=True,
        test_levels=TEST_LEVELS, stage_pairs=STAGE_PAIRS))
    print('Reuse and training-stage separation checks passed.',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['check','train','evaluate','inspect','summarize'], required=True)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--source',choices=['all','reused','new'],default='all')
    parser.add_argument('--families',nargs='+',choices=qb.FAMILIES,default=qb.FAMILIES)
    parser.add_argument('--budgets',nargs='+',type=int,default=qb.BUDGETS)
    args=parser.parse_args()
    config=setup()
    if args.mode=='check':
        checks(config)
        return
    if args.mode=='summarize':
        summarize()
        return
    specs=[s for s in specifications(config) if s['family'] in args.families and
           s['budget'] in args.budgets and
           (args.source=='all' or s['reused']==(args.source=='reused'))]
    if args.mode=='train':
        specs=[s for s in specs if not s['reused']]
    else:
        specs=[s for s in specs if (ROOT/s['checkpoint']).exists()]
    print(f'{args.mode}: {len(specs)} models, {args.workers} workers',flush=True)
    work={'train':train_one,'evaluate':evaluate_one,'inspect':inspect_one}[args.mode]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs={pool.submit(work,(s,config)):s for s in specs}
        for index,future in enumerate(as_completed(jobs),1):
            print(f'[{index}/{len(specs)}] {future.result()}',flush=True)


if __name__=='__main__':
    main()
