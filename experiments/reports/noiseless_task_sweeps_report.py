"""Plot and report the completed, matched four-family noiseless budget study."""
from datetime import datetime, timezone
from pathlib import Path
import html
import subprocess
import noiseless_task_sweeps as study

OUT = study.OUT
LABELS = {'value_linear': 'Simple value', 'value': 'Oscillatory value',
          'address_linear': 'Simple address', 'address': 'Oscillatory address'}
METHODS = {'grid': ('Fixed grid', '#7B8794', 's'),
           'adaptive': ('Adaptive', '#C77A17', '^'),
           'guided': ('Guided adaptive', '#147D86', 'o')}
FIGURE = 'noiseless_query_errors'


def one(rows, **criteria):
    found = [r for r in rows if all(r[k] == v for k,v in criteria.items())]
    assert len(found) == 1, criteria
    return found[0]


def plot(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    np = study.qb.np
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42,
                         'ps.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.5), sharex=True, sharey=True)
    for ax, (family, title) in zip(axes.flat, LABELS.items()):
        for method, (label, color, marker) in METHODS.items():
            rr = [one(summary, family=family, method=method, budget=n) for n in study.BUDGETS]
            means = np.array([r['mean_grid_sup'] for r in rr])
            sd = np.array([r['seed_sd_grid_sup'] for r in rr])
            ax.fill_between(study.BUDGETS, means-sd, means+sd, color=color, alpha=.13, lw=0)
            ax.plot(study.BUDGETS, means, color=color, lw=1.8, marker=marker,
                    ms=3.8, mfc='white', label=label)
        ax.set_title(title)
        ax.set_xlabel('Queries per task $N$')
        ax.set_ylabel('Mean maximum error')
        ax.set_xlim(2.7,14.3); ax.set_ylim(0,.52)
        ax.set_xticks(study.BUDGETS)
        ax.grid(alpha=.18)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), ncol=3,
               loc='upper center', bbox_to_anchor=(.5,1.01), frameon=False)
    fig.tight_layout(rect=(0,0,1,.955))
    for ext in ['png','pdf']:
        fig.savefig(OUT/f'{FIGURE}.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def tables(summary):
    lines = []
    for family, title in LABELS.items():
        for method, (label, _, _) in METHODS.items():
            values=[]
            for budget in [3,8,14]:
                row=one(summary,family=family,method=method,budget=budget)
                values.append(f'${row["mean_grid_sup"]:.3f}\\pm{row["seed_sd_grid_sup"]:.3f}$')
            lines.append(' & '.join([title,label]+values)+r' \\')
        lines.append(r'\addlinespace')
    (OUT/'result_tables.tex').write_text('\\newcommand{\\ResultRows}{%\n'+'\n'.join(lines)+'\n}\n',encoding='utf-8')
    gains=[]
    for family in LABELS:
        for method in METHODS:
            for budget in [8,14]:
                early=one(summary,family=family,method=method,budget=3)
                late=one(summary,family=family,method=method,budget=budget)
                delta=study.qb.np.array(early['seed_means_grid_sup'])-study.qb.np.array(late['seed_means_grid_sup'])
                gains.append(dict(family=family,method=method,budget=budget,
                                  mean_error_reduction=float(delta.mean()),
                                  seed_error_reductions=delta.tolist(),
                                  all_seeds_improve=bool((delta>0).all()),
                                  hit_at_3=early['mean_any_moving_hit'],
                                  hit_at_budget=late['mean_any_moving_hit']))
    study.write(OUT/'budget_comparisons.json',gains)


def report():
    assert (OUT/'interpretation.tex').exists(), 'Write interpretation after reviewing complete results.'
    source=r'''\documentclass[10pt]{article}
\usepackage[a4paper,margin=22mm]{geometry}
\usepackage{amsmath,amssymb,mathtools,graphicx,booktabs,microtype,placeins}
\usepackage[colorlinks=true,linkcolor=blue,urlcolor=blue]{hyperref}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\input{result_tables}
\begin{document}
\begin{center}\Large\bfseries Noiseless query budgets across four task families\end{center}
\textbf{Purpose.}
We extend the clean-training budget comparison to simple value and simple
address maps. We train 144 new agents and retain the 144 oscillatory-task
agents unchanged. The combined study uses four families, three methods,
eight budgets $N\in\{3,4,5,6,8,10,12,14\}$, and three training seeds.
Training, validation, and testing are all noiseless. Architecture and
training schedule are fixed across families and budgets within each method.
\begin{figure}[!ht]
\centering\includegraphics[width=.94\linewidth]{noiseless_query_errors.pdf}
\caption{Mean maximum reconstruction error versus query budget, using
common axes. The maximum over the evaluation grid and spike landmarks
is taken before averaging over 512 held-out tasks and three training seeds.
Shading gives the standard
deviation of the three seed means. Every budget is trained separately;
all seeds and measured reversals are retained. ``Fixed grid'' uses
predetermined locations; ``adaptive'' has no query pretraining, whereas
``guided adaptive'' receives supervised query pretraining.}
\label{fig:curves}
\end{figure}
\FloatBarrier
\input{interpretation}
\clearpage
\section*{Task families and learners}
Fix the spike radius $\delta\coloneqq0.04$. For every $a,x,u\in[0,1]$, define
\[
h_a(x)\coloneqq\max\{1-|x-a|/\delta,0\},\qquad
\tau(u)\coloneqq2\min\{u,1-u\}.
\]
For each positive integer $k$, the map $\tau^{\circ k}$ denotes $k$
compositions of $\tau$. The task maps remain fixed during training and testing.

\textbf{Value tasks.} Draw independent $a\sim\operatorname{Unif}[2/3,1]$
and $s\sim\operatorname{Unif}[0,1]$. For every $x,u\in[0,1]$, set
\[
f(x)\coloneqq a h_0(x)+s h_{1/4}(x)+v(s)h_a(x),\qquad
v(u)\coloneqq\begin{cases}u,&\text{simple value},\\
\tau^{\circ4}(u),&\text{oscillatory value}.\end{cases}
\]
The first cue reveals the moving address $a$; the second reveals $s$.
Both maps give a uniform moving height on $[0,1]$.

\textbf{Address tasks.} Draw independent $s_1,s_2\sim\operatorname{Unif}[0,1]$
and an independent bit $\beta$ equally likely to be zero or one. Define
\[
a\coloneqq\begin{cases}2/3+s_1/3,&\text{simple address},\\
2/3+\tau^{\circ5}(s_1)/3,&\text{oscillatory address},\end{cases}
\]
and $f(x)\coloneqq s_1h_0(x)+s_2h_{1/4}(x)+\beta h_a(x)$ for every
$x\in[0,1]$. Both address maps give a uniform moving location on $[2/3,1]$.
Within each simple--oscillatory comparison, spike geometry and moving-height
and location marginals agree. Value and address tasks differ in cue structure
and moving-height distribution.

\textbf{Queries.} At each call $i\in\{1,\ldots,N\}$ the agent receives
$y_i\coloneqq f(x_i)$. Define reference locations by
\begin{equation}
b_1\coloneqq0,\quad b_2\coloneqq1/4,\quad
b_{j+2}\coloneqq2/3+\frac{j-1/2}{3(N-2)}
\quad\text{for every }j\in\{1,\ldots,N-2\}.
\label{eq:grid}
\end{equation}
The fixed grid queries the locations in~\eqref{eq:grid}. Adaptive and guided
agents start at $x_1=0$. At each later call, a shared query network produces
an adjustment to $b_i$ from the earlier location--response pairs; the result
is clipped to $[0,1]$. The query network receives neither latent task
coefficients nor prediction locations. This grid baseline differs from
Experiment~1's learned global locations.

For the grid in~\eqref{eq:grid}, every $a\in[2/3,1]$ lies within
$1/[6(N-2)]$ of a query. With $\delta=0.04$, seven calls therefore suffice
to enter the support of every possible moving hat. The measured change
from $N=6$ to $N=8$ crosses this coverage threshold. Reaching the hat does
not ensure accurate reconstruction, but permits the learner to use direct
observations of the moving hat as well as the cues.

The decoder receives query histories padded to 14 slots with validity masks
and a prediction location. Adaptive and guided agents use query maps with
two hidden ReLU layers of width 32 and decoders with three hidden ReLU
layers of width 64. The
adaptive and guided agents each have 13,666 trainable parameters at every
budget. The grid decoder has width 72 and 13,753 parameters. The parameter
counts differ by less than 1\% between methods.

The theoretical distinction concerns the role of the value or address map.
The present comparison measures the behavior of learned policies under a
fixed training protocol. Each budget has separately trained weights; a
single frozen policy run for different numbers of calls is not tested here.
\clearpage
\section*{Selected results}
\begin{table}[!ht]
\centering\small\setlength{\tabcolsep}{5pt}
\caption{Mean maximum reconstruction error, with standard deviation across
three seed means. All eight budgets appear in Figure~\ref{fig:curves}.}
\begin{tabular}{@{}llrrr@{}}\toprule
Task family&Method&$N=3$&$N=8$&$N=14$\\\midrule
\ResultRows\bottomrule
\end{tabular}
\end{table}
\FloatBarrier
\section*{Training and evaluation}
Every agent receives 5,000 reconstruction updates with 32 fresh tasks per
batch. Guided agents first receive 1,500 query-pretraining updates with
128 fresh tasks per batch, targeting $1/4$ for call two and the true
moving address $a$ for later calls. Address supervision is used only in
training. Adaptive and grid agents have no pretraining stage.

Each reconstruction task uses 41 target locations: 24 independent uniform
points on $[0,1]$, the eight fixed points
$0,0.01,0.03,0.21,0.23,0.25,0.27,0.29$, and nine equally spaced points
from $a-1.5\delta$ to $a+1.5\delta$, clipped to $[0,1]$. Histories are
collected before target locations are used. The loss equally weights mean
squared error over all targets and the mean of the four largest squared
errors per task, then averages over the batch. Gradients pass through the
synthetic query responses.

Pretraining uses Adam with learning rate $10^{-3}$. Reconstruction training
uses Adam with initial rates $10^{-3}$ for the decoder and $3\cdot10^{-4}$
for query maps, with cosine decay to $3\cdot10^{-5}$ over 5,000 updates.
Query gradients are disabled for the first 250 reconstruction updates;
gradient norm is clipped at 10. Task and target-location random streams
are paired across families and budgets within each seed.

For every task $f$, let $X_f$ be the union of
$\{j/256:j\in\{0,\ldots,256\}\}$ and the landmarks
$0,1/4,a,a\pm\delta/2,a\pm\delta$, clipped to $[0,1]$.
For the reconstruction $\widehat f$ produced from one query history, define
\begin{equation}
E\coloneqq\max_{x\in X_f}|\widehat f(x)-f(x)|.
\label{eq:error}
\end{equation}
The maximum in~\eqref{eq:error} precedes averaging over 512 held-out tasks
and three training seeds. The historical implementation repeats each test
task eight times; the noiseless repetitions agree exactly and add no
independent observations. Validation selects the smallest mean maximum
error on 128 separate tasks, a 129-point grid plus the same landmarks,
and four identical noiseless repetitions, every 1,000 updates including
update zero. All three seeds are retained. Error arrays, training histories,
and selected checkpoints are stored with source hashes and replay checks.
\end{document}
'''
    (OUT/'report.tex').write_text(source,encoding='utf-8')
    for _ in range(2):
        result=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','report.tex'],
                              cwd=OUT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (OUT/'build.log').write_bytes(result.stdout)
        if result.returncode: raise RuntimeError(result.stdout.decode(errors='replace'))
    log=(OUT/'report.log').read_text(errors='replace')
    assert 'Overfull' not in log and 'undefined' not in log
    paragraphs=(OUT/'interpretation.txt').read_text(encoding='utf-8').strip().split('\n\n')
    page='''<!doctype html><html><head><meta charset="utf-8"><title>Noiseless query budgets</title>
<style>body{font:17px/1.55 system-ui,sans-serif;max-width:1050px;margin:36px auto;padding:0 24px;color:#20313a}img{width:100%}h1{font-size:30px}.note{font-size:14px;color:#59666f}</style></head><body>
<h1>Noiseless query budgets across four task families</h1><p>144 new simple-task agents and 144 unchanged oscillatory-task agents. All training, validation and evaluation use exact observations.</p>'''
    page+=f'<img src="{FIGURE}.png" alt="Four-family noiseless error versus query-budget curves">'
    page+='<p class="note">Three seeds; shading shows their standard deviation. All measured reversals retained. Each budget is trained separately. <a href="report.pdf">Self-contained report</a>.</p>'
    page+=''.join('<p>'+html.escape(p)+'</p>' for p in paragraphs)
    (OUT/'report.html').write_text(page+'</body></html>',encoding='utf-8')


def main():
    audit=study.read(OUT/'checks/audit.json')
    replay=study.read(OUT/'checks/checkpoint_replay.json')
    assert audit['agents']==288 and replay['agents']==288
    assert replay['validation_scores_exact'] and replay['all_test_metric_arrays_bitwise_equal']
    summary=study.read(OUT/'summary.json')
    assert len(summary)==96 and all(r['seeds']==[0,1,2] for r in summary)
    plot(summary); tables(summary); report()
    paths=[Path(__file__)]+[OUT/name for name in ['config.json','summary.json','results.json',
        'checks/protocol.json','checks/audit.json','checks/checkpoint_replay.json',
        'budget_comparisons.json','result_tables.tex','interpretation.tex','interpretation.txt',
        'report.tex','report.pdf','report.html',FIGURE+'.pdf',FIGURE+'.png']]
    study.write(OUT/'report_provenance.json',dict(generated_utc=datetime.now(timezone.utc).isoformat(),
        agents=288,new_agents=144,reused_agents=144,
        file_sha256={p.relative_to(study.ROOT).as_posix():study.sha(p) for p in paths}))
    print('Wrote four-family figure and self-contained report.')


if __name__=='__main__': main()
