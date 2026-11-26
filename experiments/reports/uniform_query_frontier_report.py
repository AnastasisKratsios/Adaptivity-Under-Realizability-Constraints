"""Build tables, figures, and provenance for the uniform-training frontier."""
from pathlib import Path
import hashlib
import json
import uniform_query_frontier as study

qs=study.qs
ROOT=study.ROOT
OUT=study.OUT


def one(rows,**criteria):
    selected=[r for r in rows if all(r.get(k)==v for k,v in criteria.items())]
    assert len(selected)==1,(criteria,len(selected))
    return selected[0]


def crossing_cell(row):
    if row['status']=='not_reached_at_zero':return r'\textemdash'
    if row['status']=='right_censored':return rf'$\geq{row["noise"]:.3f}$'
    assert row['status']=='bracketed'
    return f'{row["noise"]:.4f}'


def plot(rows,frontiers):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import math
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42})
    colors=['#147D86','#4267A7','#C47716','#8556A5']
    fig,ax=plt.subplots(figsize=(7.2,3.2))
    for eps,color in zip(qs.THRESHOLDS,colors):
        for seed in study.SEEDS:
            selected=[one(frontiers,budget=n,seed=seed,error_threshold=eps) for n in study.BUDGETS]
            ax.plot([r['noise'] if r['status']=='bracketed' else qs.np.nan for r in selected],
                    study.BUDGETS,color=color,lw=.65,alpha=.23)
        selected=[one(frontiers,budget=n,seed='mean',error_threshold=eps) for n in study.BUDGETS]
        ax.plot([r['noise'] if r['status']=='bracketed' else qs.np.nan for r in selected],
                study.BUDGETS,color=color,lw=1.9,marker='o',ms=4,mfc='white',
                label=rf'$\varepsilon={eps:.2f}$')
        for r in selected:
            if r['status']=='right_censored':
                ax.scatter(r['noise'],r['budget'],color=color,marker='>',s=35)
    attainable=[r['noise'] for r in frontiers if r['noise'] is not None]
    xmax=max(.20,math.ceil(max(attainable)*1.06/.025)*.025)
    ax.set_xlim(0,xmax);ax.set_ylim(2.6,20.6)
    ax.set_xticks(qs.np.arange(0,xmax+.0001,.05))
    ax.set_yticks([3,4,6,8,10,12,14,16,20])
    ax.set_xlabel(r'Observation noise SD $\eta$');ax.set_ylabel(r'Query budget $N$')
    ax.grid(alpha=.16)
    ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.02),frameon=False,fontsize=8)
    fig.tight_layout()
    for ext in ['pdf','png']:fig.savefig(OUT/f'noise_frontiers.{ext}',dpi=190,bbox_inches='tight')
    plt.close(fig)
    shown=[3,8,14,20]
    fig,axes=plt.subplots(1,4,figsize=(8.1,2.3),sharey=True)
    for ax,n in zip(axes,shown):
        selected=[one(rows,budget=n,test_noise=eta) for eta in qs.NOISE]
        for seed in study.SEEDS:
            ax.plot(qs.NOISE,[r['seed_means_grid_sup'][seed] for r in selected],
                    color=colors[0],alpha=.27,lw=.7)
        ax.plot(qs.NOISE,[r['mean_grid_sup'] for r in selected],color=colors[0],lw=1.8)
        for eps in qs.THRESHOLDS:ax.axhline(eps,color='#9AA2A8',lw=.5,ls=':',zorder=0)
        ax.axvline(.08,color='#9AA2A8',lw=.7,ls='--',zorder=0)
        ax.set_title(f'{n} queries');ax.set_xlim(0,.30);ax.set_ylim(0,.60)
        ax.set_xticks([0,.15,.30]);ax.set_xlabel(r'Noise SD $\eta$');ax.grid(alpha=.12)
    axes[0].set_ylabel('Mean grid-maximum error')
    fig.tight_layout()
    for ext in ['pdf','png']:fig.savefig(OUT/f'noise_error.{ext}',dpi=190,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,4,figsize=(8.1,2.3),sharey=True)
    for ax,n in zip(axes,shown):
        histories=[qs.read(OUT/'histories'/f'{qs.model_key(n,s)}.json') for s in study.SEEDS]
        steps=[r['step'] for r in histories[0]]
        values=qs.np.array([[r['mean_grid_sup'] for r in h] for h in histories])
        for curve in values:ax.plot(steps,curve,color=colors[0],lw=.7,alpha=.27)
        ax.plot(steps,values.mean(0),color=colors[0],marker='o',ms=2.5,lw=1.6)
        ax.set_title(f'{n} queries');ax.set_xlabel('Joint updates');ax.grid(alpha=.15)
        ax.set_xticks([0,5000,10000]);ax.set_xticklabels(['0','5,000','10,000']);ax.set_ylim(bottom=0)
    axes[0].set_ylabel('Validation mean error')
    fig.tight_layout()
    for ext in ['pdf','png']:fig.savefig(OUT/f'validation.{ext}',dpi=190,bbox_inches='tight')
    plt.close(fig)


def main():
    rows=qs.read(OUT/'summary.json')
    frontiers=qs.read(OUT/'frontiers.json')
    convergence=qs.read(OUT/'convergence.json')
    audit=qs.read(OUT/'audit.json')
    replay=qs.read(OUT/'checks/checkpoint_replay.json')
    resolution=qs.read(OUT/'resolution_audit.json')
    config=qs.read(OUT/'config.json')
    assert len(rows)==630 and len(convergence)==30
    assert audit['primary_measurements']==1890 and audit['all_training_configs_identical']
    assert audit['all_training_runs_finished_10000'] and audit['all_runs_from_scratch']
    assert replay['models']==30 and replay['arrays']==120 and resolution['conditions']==90
    for name,digest in config['source_hashes'].items():assert qs.sha(ROOT/name)==digest
    errors=[];tolerances=[]
    for n in study.BUDGETS:
        cells=[str(n)]
        for eta in [0.,.08,.16]:
            r=one(rows,budget=n,test_noise=eta)
            cells.append(rf'${r["mean_grid_sup"]:.3f}\pm{r["seed_sd_grid_sup"]:.3f}$')
        errors.append(' & '.join(cells)+r' \\')
        tolerances.append(' & '.join([str(n)]+[crossing_cell(one(frontiers,budget=n,
            seed='mean',error_threshold=eps)) for eps in qs.THRESHOLDS])+r' \\')
    selected=sum(r['best_step']==10000 for r in convergence)
    paragraph=(f'All thirty runs finish 10,000 joint updates; {selected} select the final checkpoint. '
        'All selected checkpoints reproduce their saved validation and test measurements exactly. '
        'A spatial-resolution check uses 128 tasks and four repetitions per model at noise '
        '0, 0.08, and 0.16. Increasing the grid from 257 to 1,025 points raises mean error '
        f"by at most {resolution['maximum_mean_increase']:.4f} across these 90 checks.")
    macros=['\\newcommand{\\ErrorRows}{\n'+'\n'.join(errors)+'\n}',
            '\\newcommand{\\FrontierRows}{\n'+'\n'.join(tolerances)+'\n}',
            '\\newcommand{\\ValidationParagraph}{'+paragraph+'}']
    (OUT/'result_tables.tex').write_text('\n\n'.join(macros)+'\n',encoding='utf-8')
    plot(rows,frontiers)
    previous=qs.read(OUT/'previous_artifacts_before.json')
    assert all(qs.sha(ROOT/name)==digest for name,digest in previous.items())
    sources=[OUT/name for name in ['config.json','protocol_comparison.json','summary.json','frontiers.json','convergence.json',
        'audit.json','resolution_audit.json','checks/implementation.json',
        'checks/uniform_protocol.json','checks/checkpoint_replay.json',
        'README.txt','report.tex','interpretation.tex']]
    sources += [ROOT/name for name in [*config['source_hashes'],'uniform_query_frontier_report.py']]
    provenance=dict(study='Uniform training across query budgets 3--20',
        training_runs=30,all_runs_from_scratch=True,query_budgets=study.BUDGETS,
        training_batch=128,history_slots=20,parameters=15394,hat_radius=.04,
        guidance_updates=1500,joint_updates=10000,joint_tasks_per_run=1280000,
        train_noise=.08,test_noise_levels=63,evaluation_conditions=1890,
        previous_artifact_hashes_verified=len(previous),
        sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    qs.write(OUT/'provenance.json',provenance)
    print(json.dumps(dict(tables_and_figures_written=True,training_runs=30,
                          measurements=1890,previous_artifacts_unchanged=len(previous))))


if __name__=='__main__':main()
