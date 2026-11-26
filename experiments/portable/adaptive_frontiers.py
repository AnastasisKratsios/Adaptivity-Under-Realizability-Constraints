"""Portable adaptive-only selection from the frozen four-family frontier study."""
from pathlib import Path
import argparse
import hashlib
import json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'task_family_scaling'
LABELS = {'simple_value': 'Simple value', 'hard_value': 'Oscillatory value',
          'simple_address': 'Simple address', 'hard_address': 'Oscillatory address'}
COLORS = ['#147D86', '#4267A7', '#C47716', '#8556A5']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def error_arrays(entry, levels):
    import numpy as np
    if 'packed_errors' in entry:
        with np.load(ROOT / entry['packed_errors']) as saved:
            assert saved['noise_levels'].tolist() == levels
            return saved['grid_sup']
    arrays = []
    import query_budget as qb
    for eta in levels:
        path = ROOT / entry['error_directory'] / (entry['error_prefix']+f'_test{qb.level_key(eta)}.npz')
        with np.load(path) as saved:
            arrays.append(saved['grid_sup'])
    return np.stack(arrays)


def audit():
    import numpy as np
    from query_noise_frontier import crossing
    config = read(OUT / 'config.json')
    catalog = read(OUT / 'selection.json')
    rows = read(OUT / 'results.json')
    index = {(r['condition'], r['budget'], r['seed'], r['test_noise']): r for r in rows}
    assert len(index) == len(rows) == 8316
    assert len(catalog) == 132
    for name, digest in config['source_hashes'].items():
        assert sha(ROOT / name) == digest, name
    levels = config['test_noise_levels']
    curves = {}
    for entry in catalog:
        c, n, seed = entry['condition'], entry['budget'], entry['seed']
        assert c in LABELS and sha(ROOT / entry['checkpoint']) == entry['checkpoint_sha256']
        history = read(ROOT / entry['history'])
        assert [r['step'] for r in history] == list(range(0, 10001, 1000))
        best = min(history, key=lambda r: r['mean_grid_sup'])
        assert best['step'] == entry['best_step']
        assert best['mean_grid_sup'] == entry['best_validation_error']
        arrays = error_arrays(entry, levels)
        assert arrays.shape == (63, 8, 512) and arrays.dtype == np.float32
        assert np.isfinite(arrays).all()
        means = []
        for eta, array in zip(levels, arrays):
            row = index[c, n, seed, eta]
            assert float(array.mean()) == row['mean_grid_sup']
            assert row['checkpoint_sha256'] == entry['checkpoint_sha256']
            means.append(float(array.mean()))
        curves[c, n, seed] = means
    summary, frontiers = [], []
    for c in LABELS:
        for n in config['budgets']:
            values = np.array([curves[c, n, s] for s in config['seeds']])
            for j, eta in enumerate(levels):
                summary.append(dict(condition=c, budget=n, test_noise=eta,
                    mean_error=float(values[:, j].mean()), seed_sd=float(values[:, j].std(ddof=1)),
                    seed_means=values[:, j].tolist()))
            for seed, curve in [('mean', values.mean(0)), *zip(config['seeds'], values)]:
                for eps in config['error_thresholds']:
                    frontiers.append(dict(condition=c, budget=n, seed=seed,
                        error_threshold=eps, clean_error=float(curve[0]), **crossing(levels, curve, eps)))
    assert summary == read(OUT / 'summary.json')
    assert frontiers == read(OUT / 'frontiers.json')
    result = dict(models=132, new_checkpoint_files=99, reused_checkpoint_files=33,
                  histories_verified=132, model_noise_evaluations=8316,
                  grid_maximum_arrays_verified=8316, summary_rows=2772, frontier_rows=704,
                  source_hashes_verified=True, summary_and_frontiers_exact=True)
    write(ROOT / 'verification/adaptive_frontier_audit.json', result)
    print(json.dumps(result), flush=True)
    return result


def replay(quick=False, all_noise=False):
    import task_family_scaling as study
    config = read(OUT / 'config.json')
    entries = read(OUT / 'selection.json')
    if quick:
        entries = [e for e in entries if e['budget'] == 26 and e['seed'] == 0]
    levels = config['test_noise_levels']
    latent, normal = study.qs.data(512, 8)
    val, val_noise = study.qs.data(128, 4, True)
    records = []
    for entry in entries:
        saved = study.torch.load(ROOT / entry['checkpoint'], map_location='cpu', weights_only=False)
        model = study.make_model(entry['condition'], entry['budget'], config)
        model.load_state_dict(saved['state_dict'])
        metrics, _, _ = study.qb.evaluate(model, entry['family'], config, .08, val, val_noise, ngrid=129)
        assert metrics['mean_grid_sup'] == entry['best_validation_error']
        expected = error_arrays(entry, levels)
        for eta in (levels if all_noise else [.08]):
            _, arrays, _ = study.qb.evaluate(model, entry['family'], config, eta, latent, normal)
            assert study.np.array_equal(arrays['grid_sup'], expected[levels.index(eta)])
            records.append(dict(key=entry['key'], noise=eta))
        print('Replayed adaptive frontier', entry['key'], flush=True)
    result = dict(models=len(entries), evaluations=len(records), validation_replays_exact=True,
                  grid_maximum_arrays_bitwise_equal=True, records=records)
    suffix = 'quick' if quick else ('all_noise' if all_noise else 'full')
    write(ROOT / f'verification/adaptive_frontier_replay_{suffix}.json', result)
    return result


def plot(destination):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    config = read(OUT / 'config.json')
    frontiers = read(OUT / 'frontiers.json')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.3), sharex=True, sharey=True)
    plotted = []
    for ax, family in zip(axes.flat, LABELS):
        for eps, color in zip(config['error_thresholds'], COLORS):
            rows = []
            for n in config['budgets']:
                matches = [r for r in frontiers if r['condition'] == family and r['budget'] == n
                           and r['error_threshold'] == eps and r['seed'] == 'mean']
                assert len(matches) == 1
                rows.extend(matches)
            noise = [r['noise'] if r['status'] != 'not_reached_at_zero' else np.nan for r in rows]
            ax.plot(noise, config['budgets'], color=color, lw=1.8,
                    marker='o', ms=3.8, mfc='white', mew=1.1)
            for row in rows:
                if row['status'] == 'right_censored':
                    ax.scatter(row['noise'], row['budget'], color=color, marker='>', s=36)
            plotted.extend(rows)
        ax.set_title(LABELS[family])
        ax.set_xlim(0, .30); ax.set_ylim(2, 27)
        ax.set_yticks([3, 6, 10, 14, 20, 26]); ax.set_xticks([0, .05, .10, .15, .20, .25, .30])
        ax.grid(alpha=.18)
        ax.set_xlabel(r'Observation noise SD $\eta$'); ax.set_ylabel('Queries $N$')
    handles = [Line2D([0], [0], color=c, lw=2, label=rf'$\varepsilon={eps:.2f}$')
               for eps, c in zip(config['error_thresholds'], COLORS)]
    fig.legend(handles=handles, ncol=4, loc='upper center',
               bbox_to_anchor=(.5, 1.015), frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .955))
    for ext in ['pdf', 'png']:
        fig.savefig(out / f'adaptive_frontiers_by_family.{ext}', dpi=185, bbox_inches='tight')
    plt.close(fig)
    assert len(plotted) == 176
    write(out / 'adaptive_frontier_plot_data.json', plotted)


def collect_fresh():
    """Assemble a fresh adaptive selection without duplicating value checkpoints."""
    import task_family_scaling as study
    from query_noise_frontier import crossing
    config = read(OUT / 'config.json')
    selection, rows = [], []
    for c, family in study.FAMILIES.items():
        for n in config['budgets']:
            for seed in config['seeds']:
                key = study.key_for(c, n, seed)
                folder = ROOT / ('uniform_query_frontier_26' if c == 'hard_value' else 'task_family_scaling')
                prefix = study.qs.model_key(n, seed) if c == 'hard_value' else key
                record = read(folder / 'training' / f'{prefix}.json')
                selection.append(dict(key=key, condition=c, family=family, budget=n, seed=seed,
                    checkpoint=(folder / 'models' / f'{prefix}.pt').relative_to(ROOT).as_posix(),
                    history=(folder / 'histories' / f'{prefix}.json').relative_to(ROOT).as_posix(),
                    checkpoint_sha256=record['checkpoint_sha256'], best_step=record['best_step'],
                    best_validation_error=record['best_validation_error'],
                    error_directory=(folder / 'per_task').relative_to(ROOT).as_posix(), error_prefix=prefix))
                for eta in config['test_noise_levels']:
                    row = read(folder / 'rows' / f'{prefix}_test{study.qb.level_key(eta)}.json')
                    row.update(condition=c, family=family, method='adaptive')
                    rows.append(row)
    write(OUT / 'selection.json', selection); write(OUT / 'results.json', rows)
    index = {(r['condition'], r['budget'], r['seed'], r['test_noise']): r for r in rows}
    summary, frontiers = [], []
    for c in LABELS:
        for n in config['budgets']:
            curves = study.np.array([[index[c,n,s,eta]['mean_grid_sup'] for eta in study.NOISE]
                                     for s in config['seeds']])
            for j, eta in enumerate(study.NOISE):
                summary.append(dict(condition=c, budget=n, test_noise=eta,
                    mean_error=float(curves[:,j].mean()), seed_sd=float(curves[:,j].std(ddof=1)),
                    seed_means=curves[:,j].tolist()))
            for seed, curve in [('mean',curves.mean(0)), *zip(config['seeds'],curves)]:
                for eps in config['error_thresholds']:
                    frontiers.append(dict(condition=c,budget=n,seed=seed,error_threshold=eps,
                        clean_error=float(curve[0]),**crossing(study.NOISE,curve,eps)))
    write(OUT / 'summary.json', summary); write(OUT / 'frontiers.json', frontiers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['audit', 'replay', 'figures'], default='audit')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--all-noise', action='store_true')
    args = parser.parse_args()
    if args.mode == 'audit': audit()
    elif args.mode == 'replay': replay(args.quick, args.all_noise)
    else: plot(ROOT / 'generated')
