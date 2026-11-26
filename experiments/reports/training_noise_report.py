"""Generate figures, paired comparisons and LaTeX tables for training_noise.py."""
from __future__ import annotations

import training_noise as study
from training_noise import OUT, qb, np, json, write_json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS=['#202c3b','#18878e','#df802b','#8062ab']


def main():
    study.summarize()
    rows=json.loads((OUT/'results.json').read_text())
    summary=json.loads((OUT/'summary.json').read_text())
    assert len(rows)==5616 and len(summary)==1872
    assert all(r['seeds']==[0,1,2] for r in summary)
    index={(r['family'],r['method'],r['budget'],r['pretrain_noise'],r['joint_noise'],r['test_noise']):r
           for r in summary}
    def get(f,n,p,t,s,method='guided'):
        return index[(f,method,n,p,t,s)]
    def curve(ax,f,p,t,s,metric='grid_sup',label='',color=COLORS[0],style='-',method='guided'):
        rr=[get(f,n,p,t,s,method) for n in qb.BUDGETS]
        ax.errorbar(qb.BUDGETS,[r['mean_'+metric] for r in rr],
                    yerr=[r['seed_sd_'+metric] for r in rr], label=label,
                    color=color,linestyle=style,marker='o',markersize=3,capsize=2,lw=1.4)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
        'axes.grid':True,'grid.alpha':.18,'savefig.bbox':'tight','pdf.fonttype':42})
    def save(fig,name):
        fig.savefig(OUT/'figures'/f'{name}.pdf')
        fig.savefig(OUT/'figures'/f'{name}.png',dpi=160)
        plt.close(fig)

    fig,axes=plt.subplots(2,3,figsize=(10.8,5.3),sharex=True)
    for i,f in enumerate(qb.FAMILIES):
        for j,n in enumerate([3,6,14]):
            ax=axes[i,j]
            for k,t in enumerate(study.TRAIN_LEVELS):
                rr=[get(f,n,t,t,s) for s in study.TEST_LEVELS]
                ax.errorbar(study.TEST_LEVELS,[r['mean_grid_sup'] for r in rr],
                    yerr=[r['seed_sd_grid_sup'] for r in rr],capsize=2,marker='o',ms=3,
                    color=COLORS[k],label=f'Both stages: {t:g}',lw=1.4)
            ax.set_xscale('symlog',linthresh=.0025)
            ax.set_xticks([0,.005,.02,.08,.16],['0','.005','.02','.08','.16'],
                          rotation=40,ha='right')
            ax.set_title(f'{f.capitalize()} tasks, N = {n}')
            if j==0: ax.set_ylabel('Mean grid-maximum error')
            if i==1: ax.set_xlabel('Test noise SD')
    axes[0,0].legend(fontsize=10)
    fig.tight_layout()
    save(fig,'transfer')

    fig,axes=plt.subplots(2,3,figsize=(10.8,5.2),sharex=True)
    for i,f in enumerate(qb.FAMILIES):
        for j,s in enumerate(study.TRAIN_LEVELS):
            ax=axes[i,j]
            for k,t in enumerate(study.TRAIN_LEVELS):
                curve(ax,f,t,t,s,label=f'Both stages: {t:g}',color=COLORS[k])
            ax.set_title(f'{f.capitalize()} tasks, test SD = {s:g}')
            ax.set_xticks(qb.BUDGETS)
            if j==0: ax.set_ylabel('Mean grid-maximum error')
            if i==1: ax.set_xlabel('Number of queries N')
    axes[0,0].legend(fontsize=10)
    fig.tight_layout()
    save(fig,'budgets')

    fig,axes=plt.subplots(2,2,figsize=(10.4,5.6),sharex=True)
    labels=['Clean in both stages','Noisy pretraining only','Noisy joint training only','Noisy in both stages']
    for i,f in enumerate(qb.FAMILIES):
        for j,s in enumerate([.02,.08]):
            ax=axes[i,j]
            for k,(p,t) in enumerate([(0.,0.),(s,0.),(0.,s),(s,s)]):
                curve(ax,f,p,t,s,label=labels[k],color=COLORS[k])
            ax.set_title(f'{f.capitalize()} tasks, noise SD = {s:g}')
            ax.set_xticks(qb.BUDGETS)
            if j==0: ax.set_ylabel('Mean grid-maximum error')
            if i==1: ax.set_xlabel('Number of queries N')
    handles,legend=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='lower center',ncol=2,bbox_to_anchor=(.5,-.04),fontsize=10)
    fig.tight_layout(rect=[0,.055,1,1])
    save(fig,'stages')

    fig,axes=plt.subplots(2,2,figsize=(10.4,5.5),sharex=True)
    for i,f in enumerate(qb.FAMILIES):
        for j,s in enumerate([.02,.08]):
            ax=axes[i,j]
            for k,m in enumerate(['grid','adaptive','guided']):
                for t in [0.,s]:
                    curve(ax,f,t if m=='guided' else None,t,s,method=m,
                          label=f"{dict(grid='Fixed grid',adaptive='Unguided',guided='Guided')[m]}, {'clean' if t==0 else 'noisy'}",
                          color=COLORS[k],style='--' if t==0 else '-')
            ax.set_title(f'{f.capitalize()} tasks, test SD = {s:g}')
            ax.set_xticks(qb.BUDGETS)
            if j==0: ax.set_ylabel('Mean grid-maximum error')
            if i==1: ax.set_xlabel('Number of queries N')
    handles,legend=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.04),fontsize=10)
    fig.tight_layout(rect=[0,.07,1,1])
    save(fig,'controls')

    fig,axes=plt.subplots(2,2,figsize=(10.4,5.4),sharex=True,sharey=True)
    for i,f in enumerate(qb.FAMILIES):
        for j,s in enumerate([.02,.08]):
            ax=axes[i,j]
            for k,(p,t) in enumerate([(0.,0.),(s,0.),(0.,s),(s,s)]):
                curve(ax,f,p,t,s,metric='any_moving_hit',label=labels[k],color=COLORS[k])
            ax.set_title(f'{f.capitalize()} tasks, noise SD = {s:g}')
            ax.set_ylim(0,1.04); ax.set_xticks(qb.BUDGETS)
            if j==0: ax.set_ylabel('Moving-hat hit rate')
            if i==1: ax.set_xlabel('Number of queries N')
    handles,legend=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='lower center',ncol=2,bbox_to_anchor=(.5,-.04),fontsize=10)
    fig.tight_layout(rect=[0,.055,1,1])
    save(fig,'hits')

    # Paired seed differences, never treating 4096 rollouts as independent seeds.
    comparisons=[]
    for f in qb.FAMILIES:
        for n in qb.BUDGETS:
            for s in [.02,.08]:
                for name,a,b in [
                    ('both_vs_clean',(0.,0.),(s,s)),
                    ('noisy_pretraining_given_clean_joint',(0.,0.),(s,0.)),
                    ('noisy_pretraining_given_noisy_joint',(0.,s),(s,s)),
                    ('noisy_joint_given_clean_pretraining',(0.,0.),(0.,s)),
                    ('noisy_joint_given_noisy_pretraining',(s,0.),(s,s))]:
                    before=np.array(get(f,n,*a,s)['seed_means_grid_sup'])
                    after=np.array(get(f,n,*b,s)['seed_means_grid_sup'])
                    delta=before-after
                    comparisons.append(dict(family=f,budget=n,test_noise=s,comparison=name,
                        before=list(a),after=list(b),mean_error_reduction=float(delta.mean()),
                        seed_sd_reduction=float(delta.std(ddof=1)),
                        seed_error_reductions=delta.tolist(),all_seeds_improve=bool((delta>0).all())))
    write_json(OUT/'stage_comparisons.json',comparisons)

    def cell(row,sd=True):
        return (f"{row['mean_grid_sup']:.3f}"+
                (f"\\,({row['seed_sd_grid_sup']:.3f})" if sd else ''))
    tables=[]
    def macro(name,lines):
        tables.append('\\newcommand{\\'+name+'}{%\n'+'\n'.join(lines)+'\n}')
    for f in qb.FAMILIES:
        lines=[]
        for s in [.02,.08]:
            for n in qb.BUDGETS:
                rr=[get(f,n,*pair,s) for pair in [(0.,0.),(s,0.),(0.,s),(s,s)]]
                lines.append(f'{s:g} & {n} & '+' & '.join(cell(r) for r in rr)+r' \\')
            if s==.02: lines.append(r'\midrule')
        macro(f.capitalize()+'StageRows',lines)
    lines=[]
    for f in qb.FAMILIES:
        for t in study.TRAIN_LEVELS:
            lines.append(f'{f.capitalize()} & {t:g} & '+' & '.join(
                cell(get(f,14,t,t,s),False) for s in study.TEST_LEVELS)+r' \\')
        if f=='value':lines.append(r'\midrule')
    macro('TransferRows',lines)
    lines=[]
    for f in qb.FAMILIES:
        for s in [.02,.08]:
            for n in [3,6,14]:
                rr=[get(f,n,t if m=='guided' else None,t,s,m)
                    for m in ['grid','adaptive','guided'] for t in [0.,s]]
                lines.append(f'{f.capitalize()} & {s:g} & {n} & '+
                             ' & '.join(cell(r,False) for r in rr)+r' \\')
        if f=='value':lines.append(r'\midrule')
    macro('ControlRows',lines)
    diagnostics=[json.loads(p.read_text()) for p in (OUT/'diagnostics').glob('*.json')]
    assert len(diagnostics)==624
    recovery_groups={}
    for d in diagnostics:
        spec=d['spec']
        if spec['method']!='guided':continue
        for record in d['records']:
            key=(spec['family'],spec['budget'],spec['pretrain_noise'],spec['joint_noise'],record['test_noise'])
            recovery_groups.setdefault(key,[]).append(dict(seed=spec['seed'],**record))
    recovery=[]
    for key,rr in recovery_groups.items():
        assert sorted(r['seed'] for r in rr)==[0,1,2]
        misses=sum(r['first_three_misses'] for r in rr)
        rescues=sum(r['later_rescues'] for r in rr)
        recovery.append(dict(zip(['family','budget','pretrain_noise','joint_noise','test_noise'],key),
            first_three_misses=misses,later_rescues=rescues,
            pooled_conditional_rescue_rate=rescues/misses if misses else None,
            seed_conditional_rescue_rates=[r['conditional_rescue_rate'] for r in sorted(rr,key=lambda r:r['seed'])],
            mean_any_hit_rate=float(np.mean([r['any_hit_rate'] for r in rr])),
            mean_stage_hit_rates=np.mean([r['stage_hit_rates'] for r in rr],axis=0).tolist()))
    write_json(OUT/'query_recovery.json',recovery)
    lines=[]
    for s in [.02,.08]:
        for label,p,t in [('Both clean',0.,0.),('Pretraining only',s,0.),('Joint only',0.,s),('Both noisy',s,s)]:
            r=next(r for r in recovery if r['family']=='value' and r['budget']==4 and
                   r['pretrain_noise']==p and r['joint_noise']==t and r['test_noise']==s)
            lines.append(f"{s:g} & {label} & {r['first_three_misses']:,} & {r['later_rescues']:,} & "
                         f"{100*r['pooled_conditional_rescue_rate']:.1f}\\%"+r' \\')
        if s==.02:lines.append(r'\midrule')
    macro('RescueRows',lines)
    (OUT/'comparison_tables.tex').write_text('\n\n'.join(tables)+'\n',encoding='utf-8')
    print('Five figures, stage comparisons and LaTeX tables written.')


if __name__=='__main__':
    main()
