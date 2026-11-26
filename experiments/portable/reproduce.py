"""Portable entry point for the three reported experiments.

The frozen scientific modules are imported unchanged. This wrapper selects the
reported conditions, isolates fresh runs, and avoids historical workspace audits.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')


def folders(base):
    for name in ['models','rows','per_task','examples','histories','training',
                 'resume','progress','checks','pilot']:
        (base/name).mkdir(parents=True, exist_ok=True)


def source_check():
    manifest = read(ROOT/'source_manifest.json')
    for name, digest in manifest['copied_sources_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
    for name, digest in manifest.get('portable_wrappers_sha256', {}).items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
    config = read(ROOT/'uniform_query_frontier_26/config.json')
    for name, digest in config['source_hashes'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
    config = read(ROOT/'task_family_scaling/config.json')
    for name, digest in config['source_hashes'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
    old = ROOT/'historical_sources/agentic_training_noise.py'
    assert hashlib.sha256(old.read_bytes()).hexdigest()==manifest['historical_agentic_sha256']
    return dict(frozen_sources_verified=len(manifest['copied_sources_sha256']),
                frontier_source_hashes_verified=True, adaptive_frontier_source_hashes_verified=True,
                historical_source_verified=True)


def selected_noise(row):
    eta = row['test_noise']
    return row['family']=='value' and eta in [.02,.08] and (
        (row['method']=='guided' and row['pretrain_noise'] in [0.,eta]
         and row['joint_noise'] in [0.,eta]) or
        (row['method'] in ['grid','adaptive'] and row['budget']==14
         and eta==.08 and row['joint_noise']==.08))


def array_audit():
    import agentic as ag
    result = source_check()
    total = 0
    for directory in ['results','simple_address_control','simple_value_control',
                      'query_budget_extended','training_noise_study','uniform_query_frontier_26']:
        folder = ROOT/directory
        rows = read(folder/'results.json')
        checked = 0
        for row in rows:
            name = row.get('per_task_file', f"{row.get('family')}_{row.get('method')}_seed{row.get('seed')}.npz")
            path = folder/'per_task'/name
            if not path.exists():
                continue  # Full legacy aggregate retained; subset is explicitly listed.
            with ag.np.load(path) as arrays:
                for metric in arrays.files:
                    a = arrays[metric]
                    assert ag.np.isfinite(a).all(), (directory,name,metric)
                    if 'mean_'+metric in row:
                        assert float(a.mean())==row['mean_'+metric], (directory,name,metric)
                        checked += 1
        result[directory+'_arrays'] = checked
        total += checked
    import uniform_query_frontier_26 as frontier
    frontier.configure()
    # This verifies all 33 histories, selected checkpoint hashes, 2,079 rows,
    # and 8,316 frontier metric arrays; no training or evaluation is performed.
    frontier.qs.summarize()
    cfg=read(frontier.OUT/'config.json')
    optimizer_states=0
    for n in frontier.BUDGETS:
        for seed in [0,1,2]:
            key=frontier.qs.model_key(n,seed)
            record=read(frontier.OUT/'training'/f'{key}.json')
            assert record['config']==cfg
            history=read(frontier.OUT/'histories'/f'{key}.json')
            assert [r['step'] for r in history]==list(range(0,10001,1000))
            resume=frontier.OUT/'resume'/f'{key}.pt'
            if resume.exists():
                saved=ag.torch.load(resume,map_location='cpu',weights_only=False)
                assert saved['step']==10000 and saved['config']==cfg
                optimizer_states+=1
    result['training_histories_verified']=33
    result['final_optimizer_states_verified']=optimizer_states
    result['metric_arrays_checked'] = total
    import adaptive_frontiers
    result['adaptive_frontiers'] = adaptive_frontiers.audit()
    import noiseless_budgets
    result['noiseless_budgets'] = noiseless_budgets.audit()
    write(ROOT/'verification/array_audit.json',result)
    print(json.dumps(result), flush=True)


def replay(quick, all_noise=False):
    import agentic as ag
    import query_budget as qb
    import training_noise as tn
    import uniform_query_frontier_26 as fr
    records=[]
    def compare(label, arrays, path):
        with ag.np.load(path) as old:
            for key in old.files:
                assert ag.np.array_equal(arrays[key],old[key]), (label,key)
        records.append(label)
        print('Replayed',label,flush=True)
    latent=ag.torch.rand(512,3,generator=ag.torch.Generator().manual_seed(20261006))
    for folder in ['results','simple_address_control','simple_value_control']:
        paths=sorted((ROOT/folder/'models').glob('*.pt'))
        paths=[p for p in paths if '_compiled_' not in p.name]
        if quick:
            paths=[next(p for p in paths if '_guided_seed0' in p.name)]
        for path in paths:
            saved=ag.torch.load(path,map_location='cpu',weights_only=False)
            model=ag.Learner(saved['method'],saved['family'],saved['config']['depth'])
            model.load_state_dict(saved['state_dict'])
            _,_,arrays=ag.evaluate(model,saved['family'],latent,saved['config'])
            compare(str(path.relative_to(ROOT)),arrays,ROOT/folder/'per_task'/f'{path.stem}.npz')
    rows=[r for r in read(ROOT/'training_noise_study/results.json') if selected_noise(r)]
    if quick:
        rows=[next(r for r in rows if r['budget']==4 and r['seed']==0 and
              r['method']=='guided' and r['pretrain_noise']==0 and r['joint_noise']==.02 and r['test_noise']==.02)]
    for row in rows:
        spec={k:row[k] for k in ['family','method','budget','seed','pretrain_noise','joint_noise','reused','checkpoint']}
        model,saved=tn.load_model(spec)
        task,noise=qb.data(row['tasks'],row['repeats'])
        _,arrays,_=qb.evaluate(model,row['family'],saved['config'],row['test_noise'],task,noise)
        compare(row['per_task_file'],arrays,tn.OUT/'per_task'/row['per_task_file'])
    repeated=sorted((qb.OUT/'models').glob('repeated_value_guided_n4_*_noise0p02_first.pt'))
    if quick:
        repeated=repeated[:1]
    for path in repeated:
        saved=ag.torch.load(path,map_location='cpu',weights_only=False)
        model=qb.RepeatLearner(qb.BudgetLearner('guided',3),(2,1,1))
        model.load_state_dict(saved['state_dict'])
        task,noise=qb.data(512,8)
        _,arrays,_=qb.evaluate(model,'value',saved['config'],.02,task,noise)
        key=f"trained_repeat_value_guided_n4_seed{saved['seed']}_noise0p02_first.npz"
        compare(key,arrays,qb.OUT/'per_task'/key)
    fr.configure()
    paths=sorted((fr.OUT/'models').glob('*.pt'))
    if quick:
        paths=[fr.OUT/'models/primary_value_guided_n26_seed0.pt']
    for path in paths:
        saved=ag.torch.load(path,map_location='cpu',weights_only=False)
        model=fr.Learner(saved['budget']);model.load_state_dict(saved['state_dict'])
        task,noise=fr.qs.data(512,8)
        for eta in (fr.qs.NOISE if all_noise else [.08]):
            _,arrays,_=qb.evaluate(model,'value',saved['config'],eta,task,noise)
            compare(path.stem+f'_test{qb.level_key(eta)}',arrays,
                    fr.OUT/'per_task'/f'{path.stem}_test{qb.level_key(eta)}.npz')
    name='replay_quick.json' if quick else ('replay_all_noise.json' if all_noise else 'replay_full.json')
    write(ROOT/'verification'/name,
          dict(conditions=len(records),all_arrays_bitwise_equal=True,records=records))
    import adaptive_frontiers
    adaptive_frontiers.replay(quick, all_noise)
    import noiseless_budgets
    noiseless_budgets.replay(quick)


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import three_experiments_report as old
    import uniform_query_frontier_26_report as fr
    out=ROOT/'generated';out.mkdir(exist_ok=True)
    old.OUT=out
    plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    old.address_plot();old.recovery_plot()
    noise=read(ROOT/'training_noise_study/summary.json')
    old.noise_plot(noise)
    # The historical plotter reads histories for two companion figures.
    # Supply those records locally; all generated files remain in generated/.
    (out/'histories').mkdir(exist_ok=True)
    for p in (ROOT/'uniform_query_frontier_26/histories').glob('*.json'):
        shutil.copyfile(p,out/'histories'/p.name)
    fr.OUT=out
    frontiers=read(ROOT/'uniform_query_frontier_26/frontiers.json')
    means=read(ROOT/'uniform_query_frontier_26/summary.json')
    fr.plot(means,frontiers,fr.study.BUDGETS)
    for ext in ['pdf','png']:
        shutil.copyfile(out/f'noise_frontiers.{ext}',out/f'noise_query_frontiers.{ext}')
    import adaptive_frontiers
    adaptive_frontiers.plot(out)
    import noiseless_budgets
    noiseless_budgets.plot(out)
    macro=[]
    def table(name,rows):
        macro.append('\\newcommand{\\'+name+'}{\n'+'\n'.join(' & '.join(r)+r' \\' for r in rows)+'\n}')
    first=read(ROOT/'simple_value_control/summary.json')
    table('ExperimentOneRows',[[old.NAMES[m]]+[
        cell for family in ['value_linear','value','address_linear','address']
        for cell in (old.error_cell(old.one(first,family=family,method=m)),
            f"{100*old.one(first,family=family,method=m)['mean_q3_moving_hit']:.1f}\\%")]
        for m in ['fixed','adaptive','guided','oracle']])
    for m in ['fixed','adaptive','guided','oracle']:
        macro.append('\\newcommand{\\SimpleValue'+old.NAMES[m]+'}{'+
            f"{old.one(first,family='value_linear',method=m)['mean_grid_sup']:.3f}"+'}')
    budget=read(ROOT/'query_budget_extended/summary.json')
    table('ExperimentTwoRows',[[label,old.error_cell(old.one(budget,regime=regime,
        family='value',method='guided',budget=n,noise_std=.02,allocation=allocation))]
        for n,regime,allocation,label in [(3,'trained','free','Three freely chosen queries'),
        (4,'trained_repeat','first','Four calls: repeat the first cue'),
        (4,'trained','free','Four freely chosen queries')]])
    table('FrontierToleranceRows',[[str(n)]+[f"{old.one(frontiers,budget=n,seed='mean',error_threshold=e)['noise']:.4f}"
        for e in [.10,.15,.20,.25]] for n in [8,14,20,26]])
    table('ExperimentThreeRows',[[('Noisy' if p else 'Clean'),('Noisy' if t else 'Clean')]+[
        old.error_cell(old.one(noise,family='value',method='guided',budget=n,
            pretrain_noise=p*eta,joint_noise=t*eta,test_noise=eta))
        for n,eta in [(4,.02),(14,.08)]] for p,t in [(0,0),(1,0),(0,1),(1,1)]])
    legacy_text='\n\n'.join(macro)+'\n'
    if not (ROOT/'fresh_run.json').exists():
        assert legacy_text==(ROOT/'three_experiments_frontier26/result_tables.tex').read_text(encoding='utf-8')
    adaptive=read(ROOT/'task_family_scaling/frontiers.json')
    table('AdaptiveFrontierRows',[[label,str(n)]+[
        f"{old.one(adaptive,condition=family,budget=n,seed='mean',error_threshold=e)['noise']:.4f}"
        for e in [.10,.15,.20,.25]] for family,label in adaptive_frontiers.LABELS.items()
        for n in [14,26]])
    (out/'result_tables.tex').write_text('\n\n'.join(macro)+'\n',encoding='utf-8')
    print('Rebuilt five current manuscript figures, the legacy value-only frontier, and all table macros in generated/',flush=True)


def smoke():
    import uniform_query_frontier_26 as fr
    fr.configure()
    out=ROOT/'verification/smoke'
    if out.exists():
        raise RuntimeError('Smoke output already exists; retain it or choose a fresh package copy.')
    folders(out);fr.qs.OUT=out
    config=dict(read(ROOT/'uniform_query_frontier_26/config.json'),steps=2,
        query_pretrain_steps=2,batch_tasks=4,validation_tasks=8,test_tasks=8,
        validate_every=1,decoder_warmup_steps=0)
    fr.qs.train_one((3,0,'primary',config))
    saved=fr.qs.torch.load(out/'models/primary_value_guided_n3_seed0.pt',weights_only=False)
    model=fr.Learner(3);model.load_state_dict(saved['state_dict'])
    latent,noise=fr.qs.data(8,2)
    metrics,arrays,_=fr.qs.qb.evaluate(model,'value',config,.08,latent,noise,ngrid=33)
    assert all(fr.qs.np.isfinite(a).all() for a in arrays.values())
    write(out/'smoke_result.json',dict(guidance_updates=2,joint_updates=2,
          query_budget=3,test_tasks=8,repeats=2,metrics=metrics))
    print('Tiny training and evaluation smoke check passed.',flush=True)


def train_job(job):
    kind,payload=job
    if kind=='noiseless':
        import noiseless_budgets
        return noiseless_budgets.train_job(payload)
    if kind=='one':
        import agentic as ag
        directory,method,family,seed,config=payload
        out=ROOT/directory;folders(out)
        key=f'{family}_{method}_seed{seed}'
        path=out/'rows'/f'{key}.json'
        if path.exists():return key+' cached'
        row=ag.train_one(method,family,seed,config,out);write(path,row)
        return key
    if kind=='budget':
        import query_budget as qb
        return qb.train_one(payload)
    if kind=='stage':
        import training_noise as tn
        return tn.train_one(payload)
    if kind=='frontier':
        import uniform_query_frontier_26 as fr
        return fr.train_one(payload)
    if kind=='family-frontier':
        import task_family_scaling as study
        return study.run_one(payload)
    raise ValueError(kind)


def pool(jobs,workers):
    if workers==1:
        for job in jobs:train_job(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i,result in enumerate(ex.map(train_job,jobs),1):
                print(f'Completed {i}/{len(jobs)}',flush=True)


def train_local(experiment,workers):
    assert (ROOT/'fresh_run.json').exists(), 'Use --mode train with --output to protect delivered results.'
    import agentic as ag
    import query_budget as qb
    import training_noise as tn
    import uniform_query_frontier_26 as fr
    if experiment in ['1','all']:
        jobs=[]
        for directory,families in [('results',['value','address']),
            ('simple_address_control',['address_linear']),('simple_value_control',['value_linear'])]:
            cfg=read(ROOT/directory/'config.json')
            jobs += [('one',(directory,m,f,s,cfg)) for f in families
                     for m in ['fixed','adaptive','guided','oracle'] for s in [0,1,2]]
        pool(jobs,workers)
        for directory in ['results','simple_address_control','simple_value_control']:
            write(ROOT/directory/'results.json',[read(p) for p in sorted((ROOT/directory/'rows').glob('*.json'))])
        import simple_address_control as sa
        import simple_value_control as sv
        sa.summarize(ROOT/'simple_address_control');sv.summarize(ROOT/'simple_value_control')
        import compiled_queries
        compiled_queries.main()
        import noiseless_budgets
        cfg=read(ROOT/'noiseless_task_sweeps/config.json')
        pool([('noiseless',(f,m,n,s,cfg))
              for f in noiseless_budgets.study.ALL_FAMILIES
              for m in noiseless_budgets.study.METHODS
              for n in noiseless_budgets.study.BUDGETS
              for s in noiseless_budgets.study.SEEDS],workers)
        noiseless_budgets.collect_fresh()
    if experiment in ['2','all']:
        config=read(qb.OUT/'config.json');folders(qb.OUT);folders(tn.OUT)
        jobs=[('budget',('value','guided',n,s,eta,config))
              for n in qb.BUDGETS for s in [0,1,2] for eta in [0.,.02,.08]]
        jobs += [('budget',('value',m,14,s,.08,config)) for m in ['grid','adaptive'] for s in [0,1,2]]
        pool(jobs,workers)
        cfg=read(tn.OUT/'config.json')
        specs=[s for s in tn.specifications(cfg) if s['family']=='value' and
            (s['method']=='guided' or (s['budget']==14 and s['joint_noise']==.08))]
        pool([('stage',(s,cfg)) for s in specs if not s['reused']],workers)
        tn.TEST_LEVELS=[.02,.08]
        for spec in specs:tn.evaluate_one((spec,cfg))
        tn.summarize()
    if experiment in ['3','all']:
        config=read(qb.OUT/'config.json');folders(qb.OUT)
        jobs=[('budget',('value','guided',n,s,.02,config)) for n in [3,4] for s in [0,1,2]
              if not (qb.OUT/'models'/f'value_guided_n{n}_seed{s}_noise0p02.pt').exists()]
        jobs += [('budget',('value','guided',4,s,.02,config,'first')) for s in [0,1,2]]
        pool(jobs,workers)
        qb.summarize();qb.inspect_policies()
        cfg=read(fr.OUT/'config.json');folders(fr.OUT)
        pool([('frontier',(n,s,'primary',cfg)) for n in fr.BUDGETS for s in [0,1,2]],workers)
        fr.configure()
        for n in fr.BUDGETS:
            for s in [0,1,2]:fr.evaluate_one((n,s,'primary',cfg))
        fr.summarize(fr.BUDGETS)
        import task_family_scaling as study
        import adaptive_frontiers
        cfg=read(study.OUT/'config.json');folders(study.OUT)
        pool([('family-frontier',(c,n,s,cfg)) for c in study.FAMILIES if c!='hard_value'
              for n in study.BUDGETS for s in study.SEEDS],workers)
        adaptive_frontiers.collect_fresh()
    write(ROOT/'training_completed.json',dict(experiment=experiment))


def prepare_fresh(output,experiment,workers):
    out=Path(output).resolve()
    if out.exists():raise RuntimeError('Choose an output directory that does not yet exist.')
    out.mkdir(parents=True)
    manifest=read(ROOT/'source_manifest.json')
    for name in [*manifest['copied_sources_sha256'],*manifest['portable_wrappers_sha256'],'source_manifest.json']:
        shutil.copyfile(ROOT/name,out/name)
    for folder in ['results','simple_address_control','simple_value_control','query_budget_extended',
                   'training_noise_study','uniform_query_frontier','uniform_query_frontier_26','query_scaling','task_family_scaling',
                   'noiseless_task_sweeps']:
        (out/folder).mkdir(exist_ok=True)
        shutil.copyfile(ROOT/folder/'config.json',out/folder/'config.json')
    shutil.copytree(ROOT/'historical_sources',out/'historical_sources')
    write(out/'fresh_run.json',dict(experiment=experiment,source='submission reproduction package',
        note='Saved configurations retained; all selected model weights train afresh.'))
    subprocess.run([sys.executable,str(out/'reproduce.py'),'--mode','train-local',
                    '--experiment',experiment,'--workers',str(workers)],check=True,cwd=out)


def install_assets(output):
    destination=Path(output).resolve() if output is not None else ROOT.parent/'figures/numerical'
    destination.mkdir(parents=True,exist_ok=True)
    for name in ['address_queries','noise_and_budget','query_recovery','adaptive_frontiers_by_family','noiseless_query_errors']:
        source=ROOT/'generated'/f'{name}.pdf'
        if not source.exists():raise RuntimeError('Run --mode figures first.')
        shutil.copyfile(source,destination/source.name)
    print('Copied the five numerical figure PDFs to',destination,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',required=True,choices=['sources','audit','replay','figures','install-assets','smoke','train','train-local'])
    parser.add_argument('--quick',action='store_true',help='Replay legacy representatives and one frontier model per task family.')
    parser.add_argument('--all-noise',action='store_true',help='Replay all 63 frontier noise levels, rather than only noise SD 0.08.')
    parser.add_argument('--experiment',choices=['1','2','3','all'],default='all')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--output',type=Path,help='New directory for an isolated from-scratch run.')
    args=parser.parse_args()
    if args.mode=='sources':print(json.dumps(source_check()))
    elif args.mode=='audit':array_audit()
    elif args.mode=='replay':replay(args.quick,args.all_noise)
    elif args.mode=='figures':figures()
    elif args.mode=='install-assets':install_assets(args.output)
    elif args.mode=='smoke':smoke()
    elif args.mode=='train':
        if args.output is None:parser.error('--output is required for train')
        prepare_fresh(args.output,args.experiment,args.workers)
    elif args.mode=='train-local':train_local(args.experiment,args.workers)


if __name__=='__main__':
    main()
