"""Observation-noise robustness of the three-query tent-map agents.

Run --mode evaluate for saved clean models, --mode train for matched-noise
training, or --mode summarize to regenerate tables and scientific figures.
This experiment adds noise to responses, not query locations or target labels.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from agentic import (
    ROOT, Learner, Tasks, evaluation_points, training_points, tent,
    torch, np, json, copy, time, csv, argparse,
)


METHODS = ['fixed', 'adaptive', 'guided', 'oracle']
FAMILIES = ['value', 'address']
LEVELS = [0., .001, .0025, .005, .01, .02, .04, .08, .16]
TRAIN_LEVELS = [.005, .02, .08]
METRICS = ['grid_sup', 'grid_mse', 'moving_peak_error', 'q3_moving_hit',
           'q2_static_hit', 'q3_address_error']
SOURCE = ROOT / 'results'
OUT = ROOT / 'noise_study'


def write_json(path, value):
    # Workers write separate files. Atomic replacement also lets the parent
    # summarize completed rows while other workers are still running.
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def level_key(level):
    return f'{level:.6f}'.rstrip('0').rstrip('.').replace('.', 'p')


class NoisyLearner(Learner):
    """Keep neural policies unchanged; define prescribed rules on noisy data."""
    def collect(self, query, batch):
        if self.method != 'oracle':
            return super().collect(query, batch)
        x1 = torch.zeros(batch)
        y1 = query(x1)
        x2 = torch.full((batch,), .25)
        y2 = query(x2)
        # Project the observed coefficient to its known domain before using
        # the noiseless rule. This is a plug-in control, not an optimal policy
        # for noisy observations. Keep the raw noisy response in the context.
        if self.family == 'value':
            x3 = torch.clamp(y1, 2/3, 1.)
        else:
            coefficient = torch.clamp(y1, 0., 1.)
            x3 = 2/3 + tent(coefficient, self.depth + 1)/3
        y3 = query(x3)
        return torch.stack((x1, y1, x2, y2, x3, y3), dim=1)


def noisy_query(task, errors):
    assert errors.shape == (task.batch, 3)
    def query(x):
        stage = task.calls
        return task.query(x) + errors[:, stage]
    return query


def evaluation_data(count=512, repeats=8, validation=False):
    task_seed = 911 if validation else 20261006
    noise_seed = 184001 if validation else 284001
    latent = torch.rand(count, 3, generator=torch.Generator().manual_seed(task_seed))
    standard = torch.randn(repeats, count, 3,
        generator=torch.Generator().manual_seed(noise_seed))
    return latent, standard


def evaluate_noise(model, family, config, level, latent, standard, ngrid=257,
                   corruption='all'):
    """Spatial max, then average noise repetitions/tasks; never reverse order."""
    repeats, count, _ = standard.shape
    assert count == len(latent)
    z = latent.repeat(repeats, 1)
    errors = level * standard.reshape(-1, 3).clone()
    if corruption == 'first':
        errors[:, 1:] = 0
    elif corruption == 'last':
        errors[:, :2] = 0
    else:
        assert corruption == 'all'
    parts = {metric: [] for metric in METRICS}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(z), 32):
            task = Tasks(family, z[start:start+32], config['depth'], config['delta'])
            context = model.collect(noisy_query(task, errors[start:start+32]), task.batch)
            assert task.calls == 3
            assert torch.all((context[:, ::2] >= 0) & (context[:, ::2] <= 1))
            x = evaluation_points(task, ngrid)
            prediction = model.reconstruct(context, x)
            target = task.values(x)
            assert torch.isfinite(prediction).all()
            error = torch.abs(prediction - target)
            distance = torch.abs(context[:, 4] - task.address)
            values = {
                'grid_sup': error.max(1).values,
                'grid_mse': (error[:, :ngrid] ** 2).mean(1),
                'moving_peak_error': error[:, ngrid+2],
                'q3_moving_hit': (distance < config['delta']).float(),
                'q2_static_hit': (torch.abs(context[:, 2] - .25) < config['delta']).float(),
                'q3_address_error': distance,
            }
            for metric, value in values.items():
                parts[metric].append(value.numpy())
    arrays = {m: np.concatenate(v).reshape(repeats, count) for m, v in parts.items()}
    return {f'mean_{m}': float(v.mean()) for m, v in arrays.items()}, arrays


def load_clean(method, family, seed, config):
    # Checkpoints were produced locally by this experiment.
    saved = torch.load(SOURCE/'models'/f'{family}_{method}_seed{seed}.pt',
                       map_location='cpu', weights_only=False)
    model = NoisyLearner(method, family, config['depth'])
    model.load_state_dict(saved['state_dict'])
    return model


def verification(config):
    clean_rows = json.loads((SOURCE/'results.json').read_text())
    latent, standard = evaluation_data(config['test_tasks'], 1)
    deviations = []
    for row in clean_rows:
        model = load_clean(row['method'], row['family'], row['seed'], config)
        metrics, _ = evaluate_noise(model, row['family'], config, 0., latent, standard)
        deviations.append(abs(metrics['mean_grid_sup'] - row['mean_grid_sup']))
    assert max(deviations) < 1e-6

    # Prescribed policies expose two transparent effects of response noise.
    z = torch.tensor([[.2, .37, .8], [.6, .4, .8]])
    errors = torch.tensor([[.003, -.02, .04], [-.002, .01, -.03]])
    for family in FAMILIES:
        task = Tasks(family, z, config['depth'], config['delta'])
        model = NoisyLearner('oracle', family, config['depth'])
        c = model.collect(noisy_query(task, errors), task.batch)
        assert task.calls == 3
        for j in range(3):
            assert torch.allclose(c[:, 2*j+1], task.values(c[:, 2*j]) + errors[:, j], atol=1e-6)
        expected = torch.clamp(task.c0 + errors[:, 0], 2/3, 1.) if family == 'value' else (
            2/3 + tent(torch.clamp(task.c0 + errors[:, 0], 0., 1.), config['depth']+1)/3)
        assert torch.allclose(c[:, 4], expected, atol=1e-6)

    task = Tasks('value', z, config['depth'], config['delta'])
    agent = NoisyLearner('guided', 'value', config['depth'])
    c = agent.collect(noisy_query(task, errors), task.batch)
    points = evaluation_points(task, 33)
    loss = ((agent.reconstruct(c, points) - task.values(points))**2).mean()
    loss.backward()
    gradients = {name: sum(float(p.grad.abs().sum()) for p in getattr(agent, name).parameters()
                          if p.grad is not None) for name in ['q2', 'q3']}
    assert all(v > 0 for v in gradients.values())
    result = {
        'zero_noise_max_difference_from_original_means': max(deviations),
        'zero_noise_models_checked': len(deviations),
        'three_noisy_calls_verified': True,
        'observed_values_equal_clean_values_plus_assigned_noise': True,
        'prescribed_rules_use_noisy_history_only': True,
        'noisy_training_query_gradient_L1': gradients,
        'paired_noise': 'Identical task/query-index normal draws across methods, levels and model seeds',
    }
    write_json(OUT/'checks.json', result)
    print('Checks passed; zero-noise maximum deviation:', max(deviations), flush=True)


def save_measurement(model, family, method, seed, config, level, train_level,
                     regime, latent, standard, corruption='all'):
    metrics, arrays = evaluate_noise(model, family, config, level, latent, standard,
                                    corruption=corruption)
    key = f'{regime}_{family}_{method}_seed{seed}_noise{level_key(level)}_{corruption}'
    if train_level:
        key += f'_trained{level_key(train_level)}'
    np.savez_compressed(OUT/'per_task'/f'{key}.npz', **arrays)
    row = dict(regime=regime, family=family, method=method, seed=seed,
               noise_std=level, train_noise_std=train_level, corruption=corruption,
               repeats=len(standard), tasks=len(latent), per_task_file=f'{key}.npz', **metrics)
    write_json(OUT/'rows'/f'{key}.json', row)
    return row


def clean_sweep(config, levels, repeats):
    latent, standard = evaluation_data(config['test_tasks'], repeats)
    for family in FAMILIES:
        for seed in config['seeds']:
            for method in METHODS:
                model = load_clean(method, family, seed, config)
                for level in levels:
                    row = save_measurement(model, family, method, seed, config, level, 0.,
                                           'clean_training', latent, standard)
                    print(f'clean {family} {method} seed={seed} noise={level:g}: '
                          f'error={row["mean_grid_sup"]:.4f}, hit={row["mean_q3_moving_hit"]:.1%}',
                          flush=True)


def pretrain_noisy_queries(model, family, config, seed, level):
    tasks_rng = torch.Generator().manual_seed(33000+seed)
    noise_rng = torch.Generator().manual_seed(43000+seed)
    optimizer = torch.optim.Adam(list(model.q2.parameters())+list(model.q3.parameters()), lr=1e-3)
    model.train()
    for _ in range(config['query_pretrain_steps']):
        task = Tasks(family, torch.rand(128, 3, generator=tasks_rng), config['depth'], config['delta'])
        errors = torch.randn(128, 3, generator=noise_rng)*level
        context = model.collect(noisy_query(task, errors), task.batch)
        loss = ((context[:, 2]-.25)**2).mean()+((context[:, 4]-task.address)**2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def matched_train(job):
    family, method, seed, level, config, repeats = job
    key = f'{family}_{method}_seed{seed}_noise{level_key(level)}'
    torch.manual_seed(4200+seed)
    model = NoisyLearner(method, family, config['depth'])
    start = time.perf_counter()
    if method == 'guided':
        pretrain_noisy_queries(model, family, config, seed, level)
    task_rng = torch.Generator().manual_seed(60000+seed)
    noise_rng = torch.Generator().manual_seed(98000+seed)
    validation, validation_noise = evaluation_data(config['validation_tasks'], 4, True)
    query_parameters = []
    if method in ['adaptive', 'guided']:
        query_parameters = list(model.q2.parameters())+list(model.q3.parameters())
    elif method == 'fixed':
        query_parameters = [model.locations]
    groups = [{'params': model.decoder.parameters(), 'lr': 1e-3}]
    if query_parameters:
        groups.append({'params': query_parameters, 'lr': 3e-4})
    optimizer = torch.optim.Adam(groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
        T_max=config['steps'], eta_min=3e-5)
    best_score = float('inf')
    best_state = None
    best_step = 0
    history = []
    for step in range(config['steps']+1):
        if step % config['validate_every'] == 0 or step == config['steps']:
            metrics, _ = evaluate_noise(model, family, config, level, validation,
                                        validation_noise, ngrid=129)
            history.append(dict(step=step, **metrics))
            if metrics['mean_grid_sup'] < best_score:
                best_score = metrics['mean_grid_sup']
                best_state = copy.deepcopy(model.state_dict())
                best_step = step
            if step == config['steps']:
                break
        model.train()
        task = Tasks(family, torch.rand(config['batch_tasks'], 3, generator=task_rng),
                     config['depth'], config['delta'])
        errors = torch.randn(config['batch_tasks'], 3, generator=noise_rng)*level
        context = model.collect(noisy_query(task, errors), task.batch)
        assert task.calls == 3
        x = training_points(task, task_rng)
        squared = (model.reconstruct(context, x)-task.values(x).detach())**2
        loss = .5*squared.mean()+.5*squared.topk(4, dim=1).values.mean()
        optimizer.zero_grad()
        loss.backward()
        if step < config['decoder_warmup_steps']:
            for p in query_parameters:
                p.grad = None
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        optimizer.step()
        scheduler.step()
    model.load_state_dict(best_state)
    torch.save(dict(state_dict=best_state, method=method, family=family,
                    train_noise_std=level, config=config), OUT/'models'/f'{key}.pt')
    write_json(OUT/'histories'/f'{key}.json', history)
    latent, standard = evaluation_data(config['test_tasks'], repeats)
    row = save_measurement(model, family, method, seed, config, level, level,
                           'matched_training', latent, standard)
    row.update(best_step=best_step, training_seconds=time.perf_counter()-start)
    write_json(OUT/'training'/f'{key}.json', row)
    return row


def attribution(config, repeats):
    """Corrupt first or final response alone; no alternate model is trained."""
    latent, standard = evaluation_data(config['test_tasks'], repeats)
    for family in FAMILIES:
        for method in ['guided', 'oracle']:
            for seed in config['seeds']:
                model = load_clean(method, family, seed, config)
                for level in [.005, .02, .08]:
                    for corruption in ['first', 'last']:
                        row = save_measurement(model, family, method, seed, config,
                            level, 0., 'attribution', latent, standard, corruption)
                        print(f'attribution {family} {method} seed={seed} '
                              f'noise={level:g} {corruption}: {row["mean_grid_sup"]:.4f}', flush=True)


def summarize():
    rows = [json.loads(p.read_text()) for p in sorted((OUT/'rows').glob('*.json'))]
    write_json(OUT/'results.json', rows)
    if not rows:
        return
    with (OUT/'results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    group_fields = ['regime', 'family', 'method', 'noise_std', 'train_noise_std', 'corruption']
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in group_fields), []).append(row)
    summaries = []
    for key, rr in groups.items():
        record = dict(zip(group_fields, key))
        record['seeds'] = len(rr)
        for metric in METRICS:
            v = np.array([r[f'mean_{metric}'] for r in rr])
            record[f'mean_{metric}'] = float(v.mean())
            record[f'seed_sd_{metric}'] = float(v.std(ddof=1)) if len(v)>1 else 0.
        summaries.append(record)
    summaries.sort(key=lambda r: (r['regime'], r['family'], r['noise_std'], r['method'], r['corruption']))
    write_json(OUT/'summary.json', summaries)

    # Paired task differences: average noise repetitions and model seeds first,
    # then bootstrap tasks. This interval is conditional on fitted models and
    # is deliberately distinct from the seed SD reported in the main table.
    comparisons = []
    for regime in ['clean_training', 'matched_training']:
        for family in FAMILIES:
            levels = sorted({r['noise_std'] for r in rows if r['regime']==regime and r['family']==family})
            for level in levels:
                for method in ['adaptive', 'guided', 'oracle']:
                    select = lambda m: sorted([r for r in rows if r['regime']==regime and
                        r['family']==family and r['noise_std']==level and r['method']==m], key=lambda r:r['seed'])
                    fixed, alternative = select('fixed'), select(method)
                    if not fixed or [r['seed'] for r in fixed] != [r['seed'] for r in alternative]:
                        continue
                    differences = []
                    for a, b in zip(fixed, alternative):
                        with np.load(OUT/'per_task'/a['per_task_file']) as aa, np.load(OUT/'per_task'/b['per_task_file']) as bb:
                            differences.append((aa['grid_sup']-bb['grid_sup']).mean(axis=0))
                    per_task = np.mean(differences, axis=0)
                    rng = np.random.default_rng(4129)
                    bootstrap = per_task[rng.integers(0,len(per_task),(2000,len(per_task)))].mean(axis=1)
                    comparisons.append(dict(regime=regime, family=family, method=method,
                        noise_std=level, seeds=len(fixed),
                        mean_fixed_minus_method=float(per_task.mean()),
                        task_bootstrap_ci95_low=float(np.quantile(bootstrap,.025)),
                        task_bootstrap_ci95_high=float(np.quantile(bootstrap,.975)),
                        seed_sd_difference=float(np.std([d.mean() for d in differences],ddof=1))
                            if len(differences)>1 else 0.))
    write_json(OUT/'comparisons.json', comparisons)
    plot_results(summaries)
    write_latex_tables(summaries)


def write_latex_tables(rows):
    """Keep the report's numerical tables tied to saved measurements."""
    def find(regime, family, method, level, corruption='all'):
        return next((r for r in rows if r['regime'] == regime and
                     r['family'] == family and r['method'] == method and
                     r['noise_std'] == level and r['corruption'] == corruption
                     and r['seeds'] == 3), None)

    def cell(row, uncertainty=True):
        if row is None:
            return '--'
        result = f"{row['mean_grid_sup']:.3f}"
        if uncertainty:
            result += rf"\pm {row['seed_sd_grid_sup']:.3f}"
        return '$' + result + '$'

    lines = [r'\newcommand{\MatchedNoiseTable}{%',
             r'\begin{tabular}{@{}llrrrr@{}}', r'\toprule',
             r'Family & $\eta$ & Fixed & Reconstruction-only & Guided & Prescribed\\',
             r'\midrule']
    for family in FAMILIES:
        for i, level in enumerate([0.] + TRAIN_LEVELS):
            regime = 'clean_training' if level == 0 else 'matched_training'
            cells = [family.capitalize() if i == 0 else '', f'{level:g}']
            cells += [cell(find(regime, family, method, level)) for method in METHODS]
            lines.append(' & '.join(cells) + r'\\')
        if family == FAMILIES[0]:
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}}', '',
              r'\newcommand{\AttributionNoiseTable}{%',
              r'\begin{tabular}{@{}llrrrr@{}}', r'\toprule',
              r'Family & Method & Clean & First only & Final only & All three\\',
              r'\midrule']
    for family in FAMILIES:
        for method in ['guided', 'oracle']:
            cells = [family.capitalize(), 'Guided' if method == 'guided' else 'Prescribed']
            cells += [cell(find('clean_training', family, method, 0.), False)]
            cells += [cell(find('attribution', family, method, .005, c), False)
                      for c in ['first', 'last']]
            cells += [cell(find('clean_training', family, method, .005), False)]
            lines.append(' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}}']
    (OUT/'noise_tables.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def plot_results(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = dict(fixed='#727e88', adaptive='#b24a25', guided='#8556a5', oracle='#196e90')
    labels = dict(fixed='Fixed queries', adaptive='Reconstruction-only',
                  guided='Guided + joint', oracle='Prescribed rules')
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), sharex='col')
    for col, family in enumerate(FAMILIES):
        for method in METHODS:
            rr = sorted([r for r in rows if r['regime']=='clean_training' and
                r['family']==family and r['method']==method], key=lambda r:r['noise_std'])
            if not rr:
                continue
            x = np.array([r['noise_std'] for r in rr])
            for row, metric in [(0,'grid_sup'),(1,'q3_moving_hit')]:
                y = np.array([r[f'mean_{metric}'] for r in rr])
                sd = np.array([r[f'seed_sd_{metric}'] for r in rr])
                axes[row,col].plot(x,y,'o-',color=colors[method],label=labels[method],ms=4)
                axes[row,col].fill_between(x,y-sd,y+sd,color=colors[method],alpha=.1)
                axes[row,col].grid(alpha=.2)
                axes[row,col].spines[['top','right']].set_visible(False)
                axes[row,col].set_xscale('symlog',linthresh=.001)
        axes[0,col].set_title(f'{family.capitalize()} tasks',weight='bold')
        axes[1,col].set_ylim(-.02,1.04)
        axes[1,col].set_xlabel('Observation-noise standard deviation')
        axes[1,col].set_xticks([0,.001,.005,.02,.08,.16],['0','.001','.005','.02','.08','.16'])
    axes[0,0].set_ylabel('Mean task grid-maximum error')
    axes[1,0].set_ylabel('Final-query hit rate')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Clean-trained agents tested with noisy observations',weight='bold')
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(OUT/'noise_robustness.png',dpi=180)
    fig.savefig(OUT/'noise_robustness.pdf')
    plt.close(fig)

    matched = [r for r in rows if r['regime']=='matched_training']
    if not matched:
        return
    fig, axes = plt.subplots(1,2,figsize=(11.5,4.5),sharey=True)
    for col,family in enumerate(FAMILIES):
        for method in METHODS:
            rr = sorted([r for r in matched if r['family']==family and r['method']==method],key=lambda r:r['noise_std'])
            if not rr:
                continue
            x = np.array([r['noise_std'] for r in rr])
            y = np.array([r['mean_grid_sup'] for r in rr])
            sd = np.array([r['seed_sd_grid_sup'] for r in rr])
            axes[col].errorbar(x,y,yerr=sd,fmt='o-',color=colors[method],label=labels[method],capsize=3)
            clean = [next(r for r in rows if r['regime']=='clean_training' and r['family']==family
                    and r['method']==method and r['noise_std']==level) for level in x]
            axes[col].plot(x,[r['mean_grid_sup'] for r in clean],':',color=colors[method],alpha=.65)
        axes[col].set_xscale('log')
        axes[col].set_xticks(TRAIN_LEVELS,['.005','.02','.08'])
        axes[col].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axes[col].set_xlabel('Observation-noise standard deviation')
        axes[col].set_title(f'{family.capitalize()} tasks',weight='bold')
        axes[col].grid(alpha=.2)
        axes[col].spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Mean task grid-maximum error')
    axes[0].legend(fontsize=8)
    fig.suptitle('Training and testing at the same noise level',weight='bold')
    fig.text(.5,.015,'Solid: trained with observation noise. Dotted: clean-trained controls. Whiskers: seed SD.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.94))
    fig.savefig(OUT/'noise_matched_training.png',dpi=180)
    fig.savefig(OUT/'noise_matched_training.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['check','evaluate','train','attribution','summarize'],default='evaluate')
    parser.add_argument('--repeats',type=int,default=8)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--levels',type=float,nargs='+',default=LEVELS)
    parser.add_argument('--train-levels',type=float,nargs='+',default=TRAIN_LEVELS)
    args = parser.parse_args()
    for folder in ['rows','per_task','models','histories','training']:
        (OUT/folder).mkdir(parents=True,exist_ok=True)
    config = json.loads((SOURCE/'config.json').read_text())
    config['torch'] = str(torch.__version__)
    if args.mode == 'summarize':
        summarize()
        return
    if args.mode in ['check','evaluate']:
        verification(config)
        write_json(OUT/'config.json', dict(base_config=config, test_noise_levels=args.levels,
            matched_train_noise_levels=args.train_levels, noise_repetitions=args.repeats,
            observation_model='y_i=f(x_i)+noise_std*Z_i; independent standard normals',
            observation_clipping=False, clean_targets=True,
            prescribed_rule_projection='value: y1 to [2/3,1]; address: y1 to [0,1]',
            test_noise_seed=284001, test_task_seed=20261006,
            validation_noise_repetitions=4, validation_noise_seed=184001,
            training_noise_seed_base=98000, query_pretraining_noise_seed_base=43000))
        if args.mode == 'check':
            return
        clean_sweep(config,args.levels,args.repeats)
    elif args.mode == 'train':
        jobs = [(family,method,seed,level,config,args.repeats)
                for level in args.train_levels for family in FAMILIES
                for seed in config['seeds'] for method in METHODS]
        jobs = [j for j in jobs if not (OUT/'training'/f'{j[0]}_{j[1]}_seed{j[2]}_noise{level_key(j[3])}.json').exists()]
        print(f'Training {len(jobs)} models using {args.workers} workers',flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(matched_train,job) for job in jobs]
            for future in as_completed(futures):
                row = future.result()
                print(f'matched {row["family"]} {row["method"]} seed={row["seed"]} '
                      f'noise={row["noise_std"]:g}: error={row["mean_grid_sup"]:.4f}, '
                      f'hit={row["mean_q3_moving_hit"]:.1%}, {row["training_seconds"]:.1f}s',flush=True)
    else:
        attribution(config,args.repeats)
    summarize()


if __name__ == '__main__':
    main()
