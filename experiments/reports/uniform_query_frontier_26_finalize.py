"""Write numerical comparison and reproducibility records for the completed study."""
import uniform_query_frontier_26 as study

qs,ROOT,OUT=study.qs,study.ROOT,study.OUT


def one(rows,**conditions):
    selected=[r for r in rows if all(r.get(k)==v for k,v in conditions.items())]
    assert len(selected)==1
    return selected[0]


def main():
    config=qs.read(OUT/'config.json')
    old=qs.read(ROOT/'uniform_query_frontier/config.json')
    fixed=['depth','delta','steps','batch_tasks','validation_tasks','test_tasks',
        'validate_every','decoder_warmup_steps','query_pretrain_steps','repeats',
        'pretrain_batch_tasks','seeds','pretrain_noise','joint_noise','selection_noise',
        'test_noise_levels','error_thresholds','ngrid','initialization_seed_base',
        'training_task_seed_base','training_prefix_noise_seed_base','training_extra_noise_seed_base',
        'pretrain_task_seed_base','pretrain_prefix_noise_seed_base','pretrain_extra_noise_seed_base']
    assert all(config[k]==old[k] for k in fixed)
    qs.write(OUT/'protocol_comparison.json',dict(identical_fields={k:config[k] for k in fixed},
        changed_fields={k:dict(previous=old[k],current=config[k]) for k in ['budgets','max_queries','parameters']},
        noise_pairing='All budgets within each study are paired. Across studies, the first 14 noise draws agree; later draws use different array sizes.',
        full_rerun_includes_unchanged_six_pilot_models=True))
    rows=qs.read(OUT/'summary.json')
    frontiers=qs.read(OUT/'frontiers.json')
    assert sorted({r['budget'] for r in rows})==study.BUDGETS
    pilot=qs.read(OUT/'pilot/results.json')
    full=qs.read(OUT/'results.json')
    assert [r for r in full if r['budget'] in study.PILOT]==pilot
    details=[]
    for eps in qs.THRESHOLDS:
        mean=[one(frontiers,budget=n,seed='mean',error_threshold=eps) for n in study.BUDGETS]
        feasible=[r for r in mean if r['status']=='bracketed']
        reversals=[dict(from_budget=a['budget'],to_budget=b['budget'],
            tolerance_before=a['noise'],tolerance_after=b['noise'],decrease=a['noise']-b['noise'])
            for a,b in zip(feasible,feasible[1:]) if b['noise']<a['noise']]
        first,last=one(frontiers,budget=20,seed='mean',error_threshold=eps),one(frontiers,budget=26,seed='mean',error_threshold=eps)
        details.append(dict(error_threshold=eps,mean_frontier_reversals=reversals,
            tolerance_20=first['noise'],tolerance_26=last['noise'],
            relative_gain_20_to_26=last['noise']/first['noise']-1,
            seed_gains_20_to_26=[one(frontiers,budget=26,seed=s,error_threshold=eps)['noise']-
                                 one(frontiers,budget=20,seed=s,error_threshold=eps)['noise'] for s in study.SEEDS]))
    results=dict(pilot_measurements_unchanged=True,frontier_diagnostics=details,
        selected_error_rows=[r for r in rows if r['test_noise'] in [0.,.08,.16]])
    qs.write(OUT/'findings.json',results)
    print(qs.json.dumps(results))


if __name__=='__main__':main()
