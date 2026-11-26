"""Plot all retained runs of the 26-slot study and build report tables."""
import math
import uniform_query_frontier_26 as study
from uniform_query_frontier_report import one, crossing_cell

qs=study.qs
ROOT=study.ROOT
OUT=study.OUT


def plot(rows,frontiers,budgets):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42})
    colors=['#147D86','#4267A7','#C47716','#8556A5']
    fig,ax=plt.subplots(figsize=(7.2,3.4))
    for eps,color in zip(qs.THRESHOLDS,colors):
        for seed in study.SEEDS:
            selected=[one(frontiers,budget=n,seed=seed,error_threshold=eps) for n in budgets]
            ax.plot([r['noise'] if r['status']=='bracketed' else qs.np.nan for r in selected],
                    budgets,color=color,lw=.65,alpha=.23)
        selected=[one(frontiers,budget=n,seed='mean',error_threshold=eps) for n in budgets]
        ax.plot([r['noise'] if r['status']=='bracketed' else qs.np.nan for r in selected],
                budgets,color=color,lw=1.9,marker='o',ms=4,mfc='white',
                label=rf'$\varepsilon={eps:.2f}$')
        for r in selected:
            if r['status']=='right_censored':ax.scatter(r['noise'],r['budget'],color=color,marker='>',s=35)
    attainable=[r['noise'] for r in frontiers if r['noise'] is not None]
    xmax=max(.20,math.ceil(max(attainable)*1.06/.025)*.025)
    ax.set_xlim(0,xmax);ax.set_ylim(min(budgets)-.6,max(budgets)+.7)
    ax.set_xticks(qs.np.arange(0,xmax+.0001,.05))
    ax.set_yticks([n for n in budgets if n!=5])
    ax.set_xlabel(r'Observation noise SD $\eta$');ax.set_ylabel(r'Query budget $N$')
    ax.grid(alpha=.16)
    ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.02),frameon=False,fontsize=8)
    fig.tight_layout()
    for ext in ['pdf','png']:fig.savefig(OUT/f'noise_frontiers.{ext}',dpi=190,bbox_inches='tight')
    plt.close(fig)
    shown=[3,8,20,26] if len(budgets)>2 else budgets
    fig,axes=plt.subplots(1,len(shown),figsize=(8.1,2.3),sharey=True)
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
    fig,axes=plt.subplots(1,len(shown),figsize=(8.1,2.3),sharey=True)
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
    budgets=sorted({r['budget'] for r in rows})
    runs=len(budgets)*len(study.SEEDS)
    assert budgets in [study.PILOT,study.BUDGETS]
    assert len(rows)==len(budgets)*len(qs.NOISE) and len(convergence)==runs
    assert audit['primary_measurements']==runs*len(qs.NOISE) and audit['all_training_configs_identical']
    assert audit['all_training_runs_finished_10000'] and audit['all_runs_from_scratch']
    assert replay['models']==runs and replay['arrays']==runs*4 and resolution['conditions']==runs*3
    for name,digest in config['source_hashes'].items():assert qs.sha(ROOT/name)==digest
    errors=[];tolerances=[]
    for n in budgets:
        cells=[str(n)]
        for eta in [0.,.08,.16]:
            r=one(rows,budget=n,test_noise=eta)
            sd=r['seed_sd_grid_sup']
            spread=f'{sd:.4f}' if 0<sd<.0005 else f'{sd:.3f}'
            cells.append(rf'${r["mean_grid_sup"]:.3f}\pm{spread}$')
        errors.append(' & '.join(cells)+r' \\')
        tolerances.append(' & '.join([str(n)]+[crossing_cell(one(frontiers,budget=n,
            seed='mean',error_threshold=eps)) for eps in qs.THRESHOLDS])+r' \\')
    selected=sum(r['best_step']==10000 for r in convergence)
    paragraph=(f'All {runs} runs finish 10,000 joint updates; {selected} select the final checkpoint. '
        'Every selected checkpoint reproduces its saved validation and test measurements exactly. '
        'A spatial-resolution check uses 128 tasks and four repetitions per model at noise '
        '0, 0.08, and 0.16. Increasing the grid from 257 to 1,025 points raises mean error '
        f"by at most {resolution['maximum_mean_increase']:.4f} across {runs*3} checks.")
    macros=['\\newcommand{\\ErrorRows}{\n'+'\n'.join(errors)+'\n}',
            '\\newcommand{\\FrontierRows}{\n'+'\n'.join(tolerances)+'\n}',
            '\\newcommand{\\ValidationParagraph}{'+paragraph+'}']
    (OUT/'result_tables.tex').write_text('\n\n'.join(macros)+'\n',encoding='utf-8')
    plot(rows,frontiers,budgets)
    previous=qs.read(OUT/'previous_artifacts_before.json')
    assert all(qs.sha(ROOT/name)==digest for name,digest in previous.items())
    sources=[OUT/name for name in ['config.json','summary.json','frontiers.json','convergence.json',
        'audit.json','resolution_audit.json','checks/implementation.json','pilot/decision.json',
        'checks/uniform_protocol.json','checks/checkpoint_replay.json']]
    sources += [OUT/name for name in ['README.txt','report.tex','study_scope.tex','interpretation.tex',
        'protocol_comparison.json','findings.json'] if (OUT/name).exists()]
    sources += [ROOT/name for name in [*config['source_hashes'],'uniform_query_frontier_26_report.py',
        'uniform_query_frontier_26_finalize.py']]
    qs.write(OUT/'provenance.json',dict(training_runs=runs,query_budgets=budgets,
        training_batch=128,history_slots=26,parameters=17122,hat_radius=.04,
        guidance_updates=1500,joint_updates=10000,train_noise=.08,
        test_noise_levels=len(qs.NOISE),evaluation_conditions=runs*len(qs.NOISE),
        previous_artifact_hashes_verified=len(previous),
        sha256={p.relative_to(ROOT).as_posix():qs.sha(p) for p in sources}))
    print(qs.json.dumps(dict(tables_and_figures_written=True,training_runs=runs,
        measurements=runs*len(qs.NOISE),previous_artifacts_unchanged=len(previous))))


if __name__=='__main__':main()
