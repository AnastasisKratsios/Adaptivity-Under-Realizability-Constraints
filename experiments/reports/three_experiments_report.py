"""Build the figures, numerical tables, and audit trail for the concise report.

Run after simple_address_control.py and simple_value_control.py.
Existing query/noise results are read only.
Then compile three_experiments/three_experiments.tex with pdflatex twice.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import agentic as ag
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'three_experiments'
np, torch = ag.np, ag.torch
COLORS = {'fixed': '#79838A', 'adaptive': '#C36B23', 'guided': '#147D86',
          'oracle': '#333333'}
NAMES = {'fixed': 'Fixed', 'adaptive': 'Adaptive', 'guided': 'Guided',
         'oracle': 'Prescribed'}


def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8'))


def one(rows, **criteria):
    matched = [r for r in rows if all(r.get(k) == v for k, v in criteria.items())]
    assert len(matched) == 1, (criteria, len(matched))
    return matched[0]


def error_cell(row):
    return f"${row['mean_grid_sup']:.3f}\\pm{row['seed_sd_grid_sup']:.3f}$"


def save(fig, name):
    fig.savefig(OUT/f'{name}.pdf', bbox_inches='tight')
    fig.savefig(OUT/f'{name}.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def address_plot():
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.10), sharey=True)
    curves = {}
    s = torch.linspace(0, 1, 1025)
    latent = torch.stack((s, torch.full_like(s, .5), torch.ones_like(s)), dim=1)
    for ax, family, title, directory in zip(
            axes, ['address_linear', 'address'], ['Simple address', 'Oscillatory address'],
            ['simple_address_control', 'results']):
        task = ag.Tasks(family, latent)
        ax.plot(s, task.address, color='#777777', lw=1., label='True address')
        curves[family] = {'cue': s.tolist(), 'address': task.address.tolist()}
        for method in ('fixed', 'adaptive', 'guided'):
            saved = torch.load(ROOT/directory/'models'/f'{family}_{method}_seed0.pt',
                               weights_only=False)
            model = ag.Learner(method, family, saved['config']['depth'])
            model.load_state_dict(saved['state_dict'])
            model.eval()
            with torch.no_grad():
                task = ag.Tasks(family, latent)
                context = model.collect(task.query, len(s))
            curve = context[:, 4].numpy()
            curves[family][method] = curve.tolist()
            ax.plot(s, curve, color=COLORS[method], lw=1.5,
                    ls='--' if method == 'guided' else '-', label=NAMES[method])
        ax.set_title(title)
        ax.set_xlabel(r'First response $s_1$')
        ax.set_xlim(0, 1)
        ax.set_ylim(.64, 1.025)
        ax.grid(alpha=.16)
    axes[0].set_ylabel('Third query location')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=8,
               bbox_to_anchor=(.51, -.035), frameon=False)
    fig.tight_layout(rect=(0, .12, 1, 1))
    save(fig, 'address_queries')
    ag.write_json(OUT/'address_query_curves.json', curves)


def recovery_plot():
    examples = read('query_budget_extended/examples/trained_value_guided_n4_seed0_noise0p02_free.json')
    assert len(examples) >= 4
    fig, axes = plt.subplots(2, 2, figsize=(6.65, 3.0))
    xx = np.linspace(.62, 1.045, 600)
    for index, (ax, ex) in enumerate(zip(axes.flat, examples[:4]), 1):
        a, amplitude = ex['address'], ex['amplitude']
        yy = amplitude * np.maximum(0., 1.-abs(xx-a)/.04)
        ax.plot(xx, yy, color='#35424B', lw=1.5)
        ax.axvspan(a-.04, a+.04, color=COLORS['guided'], alpha=.07)
        for j, marker, color in [(2, 'o', '#C36B23'), (3, 'D', '#147D86')]:
            x, y = ex['locations'][j], ex['responses'][j]
            ax.scatter([x], [y], marker=marker, color=color, s=28, zorder=5)
            ax.annotate(str(j+1), (x, y), xytext=(4, 6), textcoords='offset points',
                        color=color, fontsize=9, weight='bold')
        ax.set_title(f'Test task {index}', fontsize=9)
        ax.set_xlim(.62, 1.045)
        ax.set_ylim(-.06, max(.20, amplitude+.12))
        ax.set_xticks([.65, .75, .85, .95])
        ax.grid(alpha=.14)
    for ax in axes[1]:
        ax.set_xlabel('Query location')
    for ax in axes[:, 0]:
        ax.set_ylabel('Response')
    legend = [Line2D([], [], color='#35424B', label='Clean moving hat'),
              Line2D([], [], color='#C36B23', marker='o', ls='', label='Query 3'),
              Line2D([], [], color='#147D86', marker='D', ls='', label='Query 4')]
    fig.legend(handles=legend, loc='lower center', ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(.5, -.02))
    fig.tight_layout(rect=(0, .075, 1, 1), h_pad=.9)
    save(fig, 'query_recovery')


def noise_plot(rows):
    budgets = [3, 4, 5, 6, 8, 10, 12, 14]
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.6), sharey=True)
    styles = [((0, 0), 'Both clean', '#79838A', 'o'),
              ((1, 0), 'Noisy pretraining only', '#C36B23', 's'),
              ((0, 1), 'Noisy joint training only', '#4267A7', '^'),
              ((1, 1), 'Both noisy', '#147D86', 'D')]
    for ax, eta in zip(axes, [.02, .08]):
        for (pp, tt), label, color, marker in styles:
            group = [one(rows, family='value', method='guided', budget=n,
                         pretrain_noise=pp*eta, joint_noise=tt*eta, test_noise=eta)
                     for n in budgets]
            ax.errorbar(budgets, [r['mean_grid_sup'] for r in group],
                        yerr=[r['seed_sd_grid_sup'] for r in group],
                        color=color, marker=marker, markersize=3.2, capsize=2,
                        linewidth=1.3, elinewidth=.6, label=label)
        ax.set_title(rf'Test noise $\eta={eta}$')
        ax.set_xticks(budgets)
        ax.set_xlim(2.5, 14.5)
        ax.set_ylim(0., .72)
        ax.set_xlabel('Number of queries')
        ax.grid(alpha=.18)
    axes[0].set_ylabel('Mean grid-maximum error')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=8, frameon=False,
               bbox_to_anchor=(.52, -.045))
    fig.tight_layout(rect=(0, .15, 1, 1))
    save(fig, 'noise_and_budget')


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    first = read('simple_value_control/summary.json')
    budget = read('query_budget_extended/summary.json')
    noise = read('training_noise_study/summary.json')
    diagnostics = read('query_budget_extended/policy_diagnostics.json')
    frontiers = read('query_noise_frontier/frontiers.json')
    requirements = read('query_noise_frontier/query_requirements.json')
    scaling = read('query_noise_frontier/scaling_diagnostics.json')
    claims = {'experiment_one': first, 'experiment_two': [], 'experiment_three': []}
    macros = []
    table = []
    for method in ('fixed', 'adaptive', 'guided', 'oracle'):
        cells = [NAMES[method]]
        for family in ('value_linear', 'value', 'address_linear', 'address'):
            r = one(first, family=family, method=method)
            assert sorted(r['seeds']) == [0, 1, 2]
            cells += [error_cell(r), f"{100*r['mean_q3_moving_hit']:.1f}\\%"]
        table.append(' & '.join(cells) + r' \\')
    macros.append('\\newcommand{\\ExperimentOneRows}{\n'+'\n'.join(table)+'\n}')
    for method in ('fixed', 'adaptive', 'guided', 'oracle'):
        r = one(first, family='value_linear', method=method)
        macros.append(f"\\newcommand{{\\SimpleValue{NAMES[method]}}}{{{r['mean_grid_sup']:.3f}}}")

    table = []
    for n, regime, allocation, label in [
            (3, 'trained', 'free', 'Three freely chosen queries'),
            (4, 'trained_repeat', 'first', 'Four calls: repeat the first cue'),
            (4, 'trained', 'free', 'Four freely chosen queries')]:
        r = one(budget, regime=regime, family='value', method='guided', budget=n,
                noise_std=.02, allocation=allocation)
        table.append(label + ' & '+error_cell(r)+r' \\')
        claims['experiment_two'].append(r)
    macros.append('\\newcommand{\\ExperimentTwoRows}{\n'+'\n'.join(table)+'\n}')
    selected_diag = [r for r in diagnostics if r['family']=='value' and
                     r['method']=='guided' and r['budget']==4 and r['noise_std']==.02]
    assert len(selected_diag) == 3
    claims['four_query_diagnostics'] = selected_diag

    claims['experiment_two_frontiers'] = frontiers
    claims['experiment_two_query_requirements'] = requirements
    claims['experiment_two_scaling_diagnostics'] = scaling
    table = []
    for eta in [.02, .04, .08, .12]:
        cells = [f'${eta:.2f}$']
        for eps in [.10, .15, .20, .25]:
            r = one(requirements, error_threshold=eps, test_noise=eta)
            n = r['minimum_tested_budget']
            cells.append(str(n) if n is not None else r'\textemdash')
        table.append(' & '.join(cells) + r' \\')
    macros.append('\\newcommand{\\FrontierBudgetRows}{\n'+'\n'.join(table)+'\n}')
    for eps, eps_name in [(.10, 'Ten'), (.15, 'Fifteen'), (.20, 'Twenty'), (.25, 'TwentyFive')]:
        for n, n_name in [(8, 'Eight'), (14, 'Fourteen')]:
            r = one(frontiers, error_threshold=eps, budget=n, seed='mean')
            assert r['status'] == 'bracketed'
            macros.append(f"\\newcommand{{\\Frontier{eps_name}{n_name}}}{{{r['noise']:.3f}}}")
    slopes = [one(scaling, error_threshold=eps)['common_budgets_8_to_14']['exponent']
              for eps in [.10, .15, .20, .25]]
    macros.append('\\newcommand{\\FrontierSlopes}{'+', '.join(f'{s:.2f}' for s in slopes)+'}')

    table = []
    for pp, tt in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        cells = ['Noisy' if pp else 'Clean', 'Noisy' if tt else 'Clean']
        for n, eta in [(4, .02), (14, .08)]:
            r = one(noise, family='value', method='guided', budget=n,
                    pretrain_noise=pp*eta, joint_noise=tt*eta, test_noise=eta)
            cells.append(error_cell(r))
            claims['experiment_three'].append(r)
        table.append(' & '.join(cells)+r' \\')
    macros.append('\\newcommand{\\ExperimentThreeRows}{\n'+'\n'.join(table)+'\n}')
    (OUT/'result_tables.tex').write_text('\n\n'.join(macros)+'\n', encoding='utf-8')
    address_plot()
    recovery_plot()
    noise_plot(noise)
    import query_noise_frontier as qnf
    qnf.plot()
    for extension in ['pdf', 'png']:
        shutil.copy2(qnf.OUT/f'noise_query_frontiers.{extension}', OUT/f'noise_query_frontiers.{extension}')
    ag.write_json(OUT/'report_data.json', claims)
    sources = [
        'simple_value_control/summary.json', 'simple_value_control/results.json',
        'simple_value_control/config.json', 'simple_value_control/checks.json',
        'simple_value_control/audit.json',
        'simple_address_control/summary.json', 'simple_address_control/results.json',
        'simple_address_control/config.json', 'simple_address_control/checks.json',
        'results/results.json', 'results/config.json',
        'query_budget_extended/summary.json', 'query_budget_extended/results.json',
        'query_budget_extended/policy_diagnostics.json',
        'query_budget_extended/examples/trained_value_guided_n4_seed0_noise0p02_free.json',
        'training_noise_study/summary.json', 'training_noise_study/config.json',
        'query_noise_frontier/config.json', 'query_noise_frontier/audit.json',
        'query_noise_frontier/results.json', 'query_noise_frontier/README.txt',
        'query_noise_frontier/summary.json', 'query_noise_frontier/frontiers.json',
        'query_noise_frontier/query_requirements.json', 'query_noise_frontier/scaling_diagnostics.json',
        'query_noise_frontier.py',
        'three_experiments/three_experiments.tex', 'three_experiments/README.txt',
        'agentic.py', 'simple_address_control.py', 'simple_value_control.py',
        'three_experiments_report.py']
    ag.write_json(OUT/'provenance.json', {
        'revision': 'Dense noise-query frontiers added to Experiment 2',
        'new_training_runs': 0,
        'new_evaluation_conditions': 816,
        'frontier_checkpoints': 24,
        'frontier_training_noise_both_stages': .08,
        'simple_control_runs_total': 24,
        'previous_results_reused': 'Original pilot, both simple controls, and query/noise results; no seed exclusions.',
        'sha256': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}})
    print('Report figures, tables, and source manifest written to', OUT)


if __name__ == '__main__':
    main()
