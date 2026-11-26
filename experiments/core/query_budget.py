"""Query budgets, repeated observations, and learned search on fixed tent tasks.

The main experiment trains a shared query map and padded-history decoder at
budgets 3, 4, 5, 6, 8, 10, 12, 14. A frozen-checkpoint experiment allocates additional
physical observations to the original three logical query stages.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from agentic import (ROOT, Tasks, mlp, evaluation_points, training_points,
                     torch, nn, np, json, copy, time, csv, argparse)
from noise_study import NoisyLearner, evaluation_data, level_key

OUT = ROOT / 'query_budget_extended'
MAX_QUERIES = 14
BUDGETS = [3, 4, 5, 6, 8, 10, 12, 14]
LEVELS = [0., .02, .08]
METHODS = ['grid', 'adaptive', 'guided']
FAMILIES = ['value', 'address']
EXAMPLE_BUDGET = 4
METRICS = ['grid_sup', 'grid_mse', 'moving_peak_error', 'any_moving_hit',
           'last_moving_hit', 'min_address_error', 'near_center_hit',
           'moving_query_count', 'first_cue_count', 'second_cue_count',
           'close_pair_fraction', 'query_spread']


def write_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def reference_grid(budget):
    # Centers of equal cells in the prior address interval. For N=3 the
    # third point is 5/6, matching the original initialization.
    moving = 2/3 + (torch.arange(budget-2)+.5)/(3*(budget-2))
    return torch.cat((torch.tensor([0., .25]), moving))


class NoisyAccess:
    """Actual scalar-response calls; the learner never receives the task."""
    def __init__(self, task, errors):
        self.task, self.errors = task, errors
        self.budget = errors.shape[1]
        self.locations, self.responses = [], []

    def __call__(self, x):
        assert x.shape == (self.task.batch,)
        assert self.task.calls < self.budget
        assert torch.all((x >= 0) & (x <= 1))
        # Tasks.query has a hard three-call limit, so enforce the new budget
        # here while using exactly the same clean function evaluation.
        y = self.task.values(x) + self.errors[:, self.task.calls]
        self.task.calls += 1
        self.locations.append(x)
        self.responses.append(y)
        return y

    def trace(self):
        assert self.task.calls == self.budget
        return torch.stack(self.locations, 1), torch.stack(self.responses, 1)


class BudgetLearner(nn.Module):
    """Identical trainable architecture across budgets, including at N=3."""
    def __init__(self, method, budget):
        super().__init__()
        self.method, self.budget = method, budget
        assert budget in BUDGETS
        self.register_buffer('base_locations', reference_grid(budget))
        # History: padded (location,response) pairs plus validity bits.
        self.decoder = mlp(3*MAX_QUERIES+1, 72 if method == 'grid' else 64, 3)
        if method != 'grid':
            self.query_map = mlp(3*MAX_QUERIES, 32, 2)
            nn.init.zeros_(self.query_map[-1].weight)
            nn.init.zeros_(self.query_map[-1].bias)

    @staticmethod
    def features(context):
        batch, used, _ = context.shape
        padding = context.new_zeros(batch, MAX_QUERIES-used, 2)
        values = torch.cat((2*context-1, padding), dim=1).flatten(1)
        valid = torch.cat((context.new_ones(batch, used),
                           context.new_zeros(batch, MAX_QUERIES-used)), dim=1)
        return torch.cat((values, valid), dim=1)

    def collect(self, query, batch):
        records = []
        for i in range(self.budget):
            x = self.base_locations[i].expand(batch)
            if i and self.method != 'grid':
                previous = torch.stack(records, dim=1)
                x = torch.clamp(x + self.query_map(self.features(previous)).squeeze(1), 0, 1)
            y = query(x)
            records.append(torch.stack((x, y), dim=1))
        return torch.stack(records, dim=1)

    def reconstruct(self, context, x):
        batch, n = x.shape
        history = self.features(context)[:, None, :].expand(batch, n, -1)
        features = torch.cat((history, 2*x[:, :, None]-1), dim=2)
        return self.decoder(features.reshape(batch*n, -1)).reshape(batch, n)


class RepeatLearner(nn.Module):
    """Three logical stages, each using an explicitly counted mean of calls."""
    def __init__(self, base, counts):
        super().__init__()
        self.base, self.counts = base, counts
        self.budget = sum(counts)

    @property
    def query_map(self):
        return self.base.query_map

    @property
    def decoder(self):
        return self.base.decoder

    def collect(self, query, batch):
        stage = 0
        def repeated(x):
            nonlocal stage
            count = self.counts[stage]
            stage += 1
            return torch.stack([query(x) for _ in range(count)], 1).mean(1)
        result = self.base.collect(repeated, batch)
        assert stage == 3
        return result

    def reconstruct(self, context, x):
        return self.base.reconstruct(context, x)


def repetition_counts(budget, allocation):
    if allocation == 'first':
        return (budget-2, 1, 1)
    if allocation == 'last':
        return (1, 1, budget-2)
    assert allocation == 'balanced'
    # Spread calls as evenly as possible; give remainders to earlier stages.
    quotient, remainder = divmod(budget, 3)
    return tuple(quotient + (stage < remainder) for stage in range(3))


def data(count=512, repeats=8, validation=False):
    # Preserve the earlier study's first three draws exactly. Separate fresh
    # draws fill calls 4-12; another independent stream supplies calls 13-14.
    # This preserves every old test/validation draw, with paired prefixes.
    latent, first = evaluation_data(count, repeats, validation)
    seed = 385001 if validation else 485001
    extra = torch.randn(repeats, count, 9,
                        generator=torch.Generator().manual_seed(seed))
    extension = torch.randn(repeats, count, MAX_QUERIES-12,
                            generator=torch.Generator().manual_seed(seed+1))
    return latent, torch.cat((first, extra, extension), dim=2)


def evaluate(model, family, config, level, latent, standard, ngrid=257,
             keep_traces=False):
    repeats, count, _ = standard.shape
    z = latent.repeat(repeats, 1)
    errors = level * standard[:, :, :model.budget].reshape(-1, model.budget)
    parts = {m: [] for m in METRICS}
    examples = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(z), 32):
            task = Tasks(family, z[start:start+32], config['depth'], config['delta'])
            access = NoisyAccess(task, errors[start:start+32])
            context = model.collect(access, task.batch)
            locations, responses = access.trace()
            x = evaluation_points(task, ngrid)
            pred = model.reconstruct(context, x)
            assert torch.isfinite(pred).all()
            error = (pred-task.values(x)).abs()
            distance = (locations-task.address[:, None]).abs()
            minimum = distance.min(1).values
            within = distance < config['delta']
            pair_dist = (locations[:, :, None]-locations[:, None, :]).abs()
            pairs = torch.triu(torch.ones(model.budget, model.budget, dtype=torch.bool), diagonal=1)
            vals = dict(grid_sup=error.max(1).values,
                        grid_mse=(error[:, :ngrid]**2).mean(1),
                        moving_peak_error=error[:, ngrid+2],
                        any_moving_hit=within.any(1).float(),
                        last_moving_hit=within[:, -1].float(),
                        min_address_error=minimum,
                        near_center_hit=(minimum < config['delta']/4).float(),
                        moving_query_count=within.float().sum(1),
                        first_cue_count=(locations.abs() < .01).float().sum(1),
                        second_cue_count=((locations-.25).abs() < .01).float().sum(1),
                        close_pair_fraction=(pair_dist[:, pairs] < .005).float().mean(1),
                        query_spread=(locations[:, 2:].max(1).values-locations[:, 2:].min(1).values))
            for m, v in vals.items():
                parts[m].append(v.numpy())
            if keep_traces and start == 0:
                for i in range(min(task.batch, 12)):
                    examples.append(dict(latent=task.latent[i].tolist(),
                        address=float(task.address[i]), amplitude=float(task.amplitude[i]),
                        locations=locations[i].tolist(), responses=responses[i].tolist()))
    arrays = {m: np.concatenate(v).reshape(repeats, count) for m, v in parts.items()}
    means = {f'mean_{m}': float(v.mean()) for m, v in arrays.items()}
    return means, arrays, examples


def load_original(family, method, seed, level, config):
    if level == 0:
        path = ROOT/'results/models'/f'{family}_{method}_seed{seed}.pt'
    else:
        path = ROOT/'noise_study/models'/f'{family}_{method}_seed{seed}_noise{level_key(level)}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    base = NoisyLearner(method, family, config['depth'])
    base.load_state_dict(saved['state_dict'])
    return base, str(path.relative_to(ROOT))


def save_measurement(model, family, method, seed, level, config, regime,
                     allocation='free', source=None):
    latent, standard = data(config['test_tasks'], config['repeats'])
    metrics, arrays, examples = evaluate(model, family, config, level, latent,
                                         standard, keep_traces=True)
    key = f'{regime}_{family}_{method}_n{model.budget}_seed{seed}_noise{level_key(level)}_{allocation}'
    np.savez_compressed(OUT/'per_task'/f'{key}.npz', **arrays)
    write_json(OUT/'examples'/f'{key}.json', examples)
    row = dict(regime=regime, family=family, method=method, budget=model.budget,
               seed=seed, noise_std=level, allocation=allocation,
               parameters=sum(p.numel() for p in model.parameters()),
               tasks=len(latent), repeats=len(standard), source=source,
               per_task_file=f'{key}.npz', **metrics)
    write_json(OUT/'rows'/f'{key}.json', row)
    return row


def check(config):
    torch.manual_seed(918)
    latent, normal = data(64, 1)
    checks = {}
    for method in METHODS:
        counts = []
        for budget in BUDGETS:
            model = BudgetLearner(method, budget)
            if method != 'grid':
                # Exercise a history-dependent policy, rather than the
                # constant zero-output initialization, in causal checks.
                nn.init.normal_(model.query_map[-1].weight, std=.02)
            counts.append(sum(p.numel() for p in model.parameters()))
            task = Tasks('value', latent[:8], config['depth'], config['delta'])
            access = NoisyAccess(task, .02*normal[0, :8, :budget])
            context = model.collect(access, task.batch)
            xx, yy = access.trace()
            assert torch.allclose(yy, task.values(xx)+access.errors, atol=1e-6)
            features = model.features(context)
            assert features.shape == (8, 3*MAX_QUERIES)
            assert torch.all(features[:, 2*MAX_QUERIES:2*MAX_QUERIES+budget] == 1)
            assert torch.all(features[:, 2*MAX_QUERIES+budget:] == 0)
            if method != 'grid':
                x = evaluation_points(task, 33)
                loss = ((model.reconstruct(context, x)-task.values(x))**2).mean()
                loss.backward()
                assert sum(float(p.grad.abs().sum()) for p in model.query_map.parameters()
                           if p.grad is not None) > 0
                # Changing only future response noise cannot alter earlier queries.
                noise2 = access.errors.clone()
                noise2[:, 2:] += .3
                ta = Tasks('value', latent[:8], config['depth'], config['delta'])
                ca = model.collect(NoisyAccess(ta, noise2), ta.batch)
                assert torch.equal(context[:, :3, 0], ca[:, :3, 0])
                changed_first = access.errors.clone()
                changed_first[:, 0] += .4
                tb = Tasks('value', latent[:8], config['depth'], config['delta'])
                cb = model.collect(NoisyAccess(tb, changed_first), tb.batch)
                assert not torch.equal(context[:, 1, 0], cb[:, 1, 0])
        assert len(set(counts)) == 1
        checks[f'{method}_parameter_count'] = counts[0]
    assert abs(checks['grid_parameter_count']/checks['adaptive_parameter_count']-1) < .01

    # All three physical repetitions allocations agree in zero noise, and N=3
    # reproduces the original evaluation using exactly the original draws.
    original = json.loads((ROOT/'noise_study/results.json').read_text())
    deviations = []
    full_latent, full_noise = data(config['test_tasks'], config['repeats'])
    for family in FAMILIES:
        for method in ['fixed', 'guided', 'oracle']:
            for level in LEVELS:
                base, _ = load_original(family, method, 0, level, config)
                model = RepeatLearner(base, (1, 1, 1))
                metrics, _, _ = evaluate(model, family, config, level, full_latent, full_noise)
                regime = 'clean_training' if level == 0 else 'matched_training'
                expected = next(r for r in original if r['regime']==regime and
                    r['family']==family and r['method']==method and r['seed']==0 and
                    r['noise_std']==level and r['corruption']=='all')
                deviations.append(abs(metrics['mean_grid_sup']-expected['mean_grid_sup']))
                if level == 0:
                    baseline, _, _ = evaluate(model, family, config, 0., latent, normal)
                    for budget in BUDGETS[1:]:
                        for allocation in ['first', 'last', 'balanced']:
                            repeated = RepeatLearner(base, repetition_counts(budget, allocation))
                            values, _, _ = evaluate(repeated, family, config, 0., latent, normal)
                            assert abs(values['mean_grid_sup']-baseline['mean_grid_sup']) < 1e-5
    assert max(deviations) < 1e-6
    for budget in BUDGETS:
        counts = repetition_counts(budget, 'balanced')
        assert sum(counts) == budget and min(counts) >= 1
        assert max(counts)-min(counts) <= 1
    checks.update(original_n3_max_error_difference=max(deviations),
                  original_n3_conditions_checked=len(deviations),
                  repeated_zero_noise_predictions_agree=True,
                  noisy_observations_verified=True, causal_history_verified=True,
                  exact_call_budgets_verified=BUDGETS,
                  gradients_reach_shared_query_map=True,
                  balanced_allocations={n:repetition_counts(n,'balanced') for n in BUDGETS})
    write_json(OUT/'checks.json', checks)
    print(json.dumps(checks, indent=2), flush=True)


def pretrain(model, family, level, seed, config):
    rng = torch.Generator().manual_seed(33000+seed)
    noise_rng = torch.Generator().manual_seed(43000+seed)
    optimizer = torch.optim.Adam(model.query_map.parameters(), lr=1e-3)
    model.train()
    for _ in range(config['query_pretrain_steps']):
        task = Tasks(family, torch.rand(128, 3, generator=rng), config['depth'], config['delta'])
        errors = torch.randn(128, MAX_QUERIES, generator=noise_rng)[:, :model.budget]*level
        access = NoisyAccess(task, errors)
        context = model.collect(access, task.batch)
        loss = ((context[:, 1, 0]-.25)**2).mean()
        loss += ((context[:, 2:, 0]-task.address[:, None])**2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def train_one(job):
    family, method, budget, seed, level, config, *extra = job
    allocation = extra[0] if extra else 'free'
    regime = 'trained_repeat' if extra else 'trained'
    key = f'{family}_{method}_n{budget}_seed{seed}_noise{level_key(level)}'
    if extra:
        key = f'repeated_{key}_{allocation}'
    torch.manual_seed(4200+seed)
    model = BudgetLearner(method, 3 if extra else budget)
    if extra:
        model = RepeatLearner(model, repetition_counts(budget, allocation))
    started = time.perf_counter()
    if method == 'guided':
        pretrain(model, family, level, seed, config)
    tasks_rng = torch.Generator().manual_seed(60000+seed)
    noise_rng = torch.Generator().manual_seed(98000+seed)
    validation, validation_noise = data(config['validation_tasks'], 4, True)
    groups = [{'params': model.decoder.parameters(), 'lr': 1e-3}]
    query_params = list(model.query_map.parameters()) if method != 'grid' else []
    if query_params:
        groups.append({'params': query_params, 'lr': 3e-4})
    optimizer = torch.optim.Adam(groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
        T_max=config['steps'], eta_min=3e-5)
    best_score, best_step, best_state = float('inf'), 0, None
    history = []
    for step in range(config['steps']+1):
        if step % config['validate_every'] == 0 or step == config['steps']:
            metrics, _, _ = evaluate(model, family, config, level, validation, validation_noise, ngrid=129)
            history.append(dict(step=step, **metrics))
            if metrics['mean_grid_sup'] < best_score:
                best_score, best_step = metrics['mean_grid_sup'], step
                best_state = copy.deepcopy(model.state_dict())
            if step == config['steps']:
                break
        model.train()
        task = Tasks(family, torch.rand(config['batch_tasks'], 3, generator=tasks_rng),
                     config['depth'], config['delta'])
        errors = torch.randn(config['batch_tasks'], MAX_QUERIES, generator=noise_rng)[:, :budget]*level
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
    model.load_state_dict(best_state)
    torch.save(dict(state_dict=best_state, family=family, method=method,
                    budget=budget, seed=seed, noise_std=level, config=config,
                    regime=regime, allocation=allocation), OUT/'models'/f'{key}.pt')
    write_json(OUT/'histories'/f'{key}.json', history)
    row = save_measurement(model, family, method, seed, level, config, regime, allocation)
    row.update(best_step=best_step, training_seconds=time.perf_counter()-started)
    write_json(OUT/'training'/f'{key}.json', row)
    return row


def repeat_sweep(config):
    for family in config['families']:
        for method in ['fixed', 'guided', 'oracle']:
            for seed in config['seeds']:
                for level in config['noise_levels']:
                    base, source = load_original(family, method, seed, level, config)
                    for budget in config['budgets']:
                        allocations = ['balanced'] if budget == 3 else ['first', 'last', 'balanced']
                        for allocation in allocations:
                            key = f'repeated_{family}_{method}_n{budget}_seed{seed}_noise{level_key(level)}_{allocation}'
                            if (OUT/'rows'/f'{key}.json').exists():
                                continue
                            model = RepeatLearner(base, repetition_counts(budget, allocation))
                            row = save_measurement(model, family, method, seed, level, config,
                                'repeated', allocation, source)
                            print(f'repeated {family} {method} seed={seed} eta={level:g} '
                                  f'N={budget} {allocation}: {row["mean_grid_sup"]:.4f}', flush=True)


def summarize():
    rows = [json.loads(p.read_text()) for p in sorted((OUT/'rows').glob('*.json'))]
    write_json(OUT/'results.json', rows)
    if not rows:
        return
    with (OUT/'results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fields = ['regime', 'family', 'method', 'budget', 'noise_std', 'allocation']
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[f] for f in fields), []).append(row)
    summaries = []
    for key, rr in groups.items():
        record = dict(zip(fields, key))
        record.update(seeds=len(rr), parameters=rr[0]['parameters'])
        for metric in METRICS:
            values = [r[f'mean_{metric}'] for r in rr]
            record[f'mean_{metric}'] = float(np.mean(values))
            record[f'seed_sd_{metric}'] = float(np.std(values, ddof=1)) if len(values)>1 else 0.
        summaries.append(record)
    summaries.sort(key=lambda r:tuple(r[f] for f in fields))
    write_json(OUT/'summary.json', summaries)
    gains = []
    for regime in ['trained', 'repeated']:
        selected = [r for r in rows if r['regime']==regime]
        for family in FAMILIES:
            for method in {r['method'] for r in selected}:
                for level in LEVELS:
                    base = {r['seed']: r for r in selected if r['family']==family and
                            r['method']==method and r['noise_std']==level and r['budget']==3}
                    for budget in BUDGETS[1:]:
                        for allocation in (['free'] if regime=='trained' else ['first','last','balanced']):
                            more = {r['seed']: r for r in selected if r['family']==family and
                                    r['method']==method and r['noise_std']==level and
                                    r['budget']==budget and r['allocation']==allocation}
                            if len(base)!=3 or set(base)!=set(more):
                                continue
                            diffs = [base[s]['mean_grid_sup']-more[s]['mean_grid_sup'] for s in sorted(base)]
                            gains.append(dict(regime=regime, family=family, method=method,
                                noise_std=level, budget=budget, allocation=allocation,
                                mean_error_reduction=float(np.mean(diffs)),
                                seed_sd_reduction=float(np.std(diffs, ddof=1)),
                                seed_error_reductions=diffs, all_seeds_improve=bool(min(diffs)>0)))
    write_json(OUT/'budget_gains.json', gains)
    matched = []
    for level in [.02,.08]:
        for budget in BUDGETS[1:]:
            free = {r['seed']:r for r in rows if r['regime']=='trained' and
                    r['family']=='value' and r['method']=='guided' and
                    r['noise_std']==level and r['budget']==budget}
            for allocation in ['first','balanced']:
                repeated = {r['seed']:r for r in rows if r['regime']=='trained_repeat' and
                            r['family']=='value' and r['method']=='guided' and
                            r['noise_std']==level and r['budget']==budget and
                            r['allocation']==allocation}
                if set(free)!={0,1,2} or set(repeated)!={0,1,2}:
                    continue
                differences = [repeated[s]['mean_grid_sup']-free[s]['mean_grid_sup'] for s in [0,1,2]]
                matched.append(dict(noise_std=level,budget=budget,allocation=allocation,
                    mean_error_reduction_from_free_queries=float(np.mean(differences)),
                    seed_sd_reduction=float(np.std(differences,ddof=1)),
                    seed_error_reductions=differences,all_seeds_favor_free_queries=bool(min(differences)>0)))
    write_json(OUT/'matched_comparisons.json', matched)
    plot(summaries)
    latex_tables(summaries)


def latex_tables(rows):
    def get(regime, family, method, budget, level, allocation='free'):
        return next((r for r in rows if r['regime']==regime and r['family']==family and
                     r['method']==method and r['budget']==budget and r['noise_std']==level and
                     r['allocation']==allocation and r['seeds']==3), None)

    def cell(r, uncertainty=True):
        if r is None:
            return '--'
        value = f"{r['mean_grid_sup']:.3f}"
        if uncertainty:
            value += rf"\pm {r['seed_sd_grid_sup']:.3f}"
        return '$' + value + '$'

    lines = []
    for family in FAMILIES:
        lines += [rf'\newcommand{{\{family.capitalize()}BudgetTable}}{{%',
                  r'\begin{tabular}{@{}llrrr@{}}', r'\toprule',
                  r'Noise SD & Calls & Fixed grid & Learned queries & Guided + joint\\', r'\midrule']
        for level in LEVELS:
            for i, budget in enumerate(BUDGETS):
                cells = [f'{level:g}' if i == 0 else '', str(budget)]
                cells += [cell(get('trained', family, method, budget, level)) for method in METHODS]
                lines.append(' & '.join(cells) + r'\\')
            if level != LEVELS[-1]:
                lines.append(r'\addlinespace')
        lines += [r'\bottomrule', r'\end{tabular}}', '']
    lines += [r'\newcommand{\RepetitionTable}{%', r'\begin{tabular}{@{}lllrrrr@{}}', r'\toprule',
              r'Family & Method & Noise SD & 3 calls & First & Final & Balanced\\', r'\midrule']
    for family in FAMILIES:
        for method in ['fixed', 'guided', 'oracle']:
            for level in [.02, .08]:
                cells = [family.capitalize(), {'fixed':'Fixed', 'guided':'Guided', 'oracle':'Prescribed'}[method], f'{level:g}']
                cells += [cell(get('repeated', family, method, 3, level, 'balanced'), False)]
                cells += [cell(get('repeated', family, method, MAX_QUERIES, level, allocation), False)
                          for allocation in ['first','last','balanced']]
                lines.append(' & '.join(cells) + r'\\')
        if family == FAMILIES[0]:
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}}']
    lines += ['', r'\newcommand{\NoiseTwoBudgetTable}{%',
              r'\begin{tabular}{@{}llrrr@{}}', r'\toprule',
              r'Family & Calls & Fixed grid & Learned queries & Guided + joint\\', r'\midrule']
    for family in FAMILIES:
        for i, budget in enumerate(BUDGETS):
            cells = [family.capitalize() if i==0 else '', str(budget)]
            cells += [cell(get('trained', family, method, budget, .02)) for method in METHODS]
            lines.append(' & '.join(cells) + r'\\')
        if family == FAMILIES[0]:
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}}', '', r'\newcommand{\MatchedRepeatTable}{%',
              r'\begin{tabular}{@{}llrrr@{}}', r'\toprule',
              r'Noise SD & Calls & Repeat first cue & Balanced repeats & Free queries\\', r'\midrule']
    for level in [.02,.08]:
        for budget in BUDGETS[1:]:
            cells = [f'{level:g}', str(budget),
                     cell(get('trained_repeat','value','guided',budget,level,'first')),
                     cell(get('trained_repeat','value','guided',budget,level,'balanced')),
                     cell(get('trained','value','guided',budget,level))]
            lines.append(' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}}']
    lines += ['', r'\newcommand{\ValueTrendTable}{%', r'\begin{tabular}{@{}lrrr@{}}',
              r'\toprule', r'Calls & No noise & 2\% noise & 8\% noise\\', r'\midrule']
    for budget in BUDGETS:
        cells = [str(budget)] + [cell(get('trained','value','guided',budget,level)) for level in LEVELS]
        lines.append(' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}}']
    diagnostics = OUT/'policy_diagnostics.json'
    if diagnostics.exists():
        records = json.loads(diagnostics.read_text())
        records = sorted([r for r in records if r['family']=='value' and r['method']=='guided' and
                          r['budget']==EXAMPLE_BUDGET and r['noise_std']==.02], key=lambda r:r['seed'])
    else:
        records = []
    lines += ['', r'\newcommand{\PolicyTable}{%', r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
              rf'Seed & Query 3 hit & Query {EXAMPLE_BUDGET} hit & Any query hit & Misses recovered\\', r'\midrule']
    for record in records:
        hits = record['moving_hit_rate_by_stage']
        cells = [str(record['seed'])] + [f'{100*v:.1f}'+r'\%' for v in
                 [hits[2],hits[EXAMPLE_BUDGET-1],record['any_hit_rate'],record['fraction_initial_misses_rescued'] or 0.]]
        lines.append(' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}}']
    (OUT/'budget_tables.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = dict(grid='#657781', adaptive='#c36437', guided='#8556a5')
    labels = dict(grid='Fixed grid', adaptive='Learned queries', guided='Guided + joint')
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.7), sharex=True, sharey='row')
    for i, family in enumerate(FAMILIES):
        for j, level in enumerate(LEVELS):
            for method in METHODS:
                rr = sorted([r for r in rows if r['regime']=='trained' and r['family']==family
                    and r['method']==method and r['noise_std']==level], key=lambda r:r['budget'])
                if not rr:
                    continue
                axes[i,j].errorbar([r['budget'] for r in rr], [r['mean_grid_sup'] for r in rr],
                    yerr=[r['seed_sd_grid_sup'] for r in rr], fmt='o-', capsize=3,
                    color=colors[method], label=labels[method])
            axes[i,j].set_title(f'{family.capitalize()}, noise SD {level:g}')
            axes[i,j].set_xticks(BUDGETS)
            axes[i,j].grid(alpha=.2)
            axes[i,j].spines[['top','right']].set_visible(False)
    axes[0,0].legend(fontsize=9)
    for ax in axes[:,0]:
        ax.set_ylabel('Mean task grid-maximum error')
    for ax in axes[1]:
        ax.set_xlabel('Actual query budget')
    fig.suptitle('Additional queries at fixed network size', weight='bold')
    fig.tight_layout(rect=(0,0,1,.96))
    for ext in ['png', 'pdf']:
        fig.savefig(OUT/f'query_budget.{ext}', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True)
    for ax, level in zip(axes, [.02, .08]):
        for regime, allocation, label, color in [
            ('trained','free','Free queries','#8556a5'),
            ('trained_repeat','first','Repeat first cue','#196e90'),
            ('trained_repeat','balanced','Balanced repetitions','#b36d28')]:
            selected = [r for r in rows if r['regime']==regime and r['family']=='value' and
                        r['method']=='guided' and r['noise_std']==level and r['allocation']==allocation]
            if regime == 'trained_repeat':
                selected += [r for r in rows if r['regime']=='trained' and r['family']=='value'
                             and r['method']=='guided' and r['noise_std']==level and r['budget']==3]
            selected.sort(key=lambda r:r['budget'])
            if selected:
                ax.errorbar([r['budget'] for r in selected], [r['mean_grid_sup'] for r in selected],
                            yerr=[r['seed_sd_grid_sup'] for r in selected], fmt='o-', capsize=3,
                            color=color, label=label)
        ax.set_title(f'Value tasks, noise SD {level:g}')
        ax.set_xticks(BUDGETS)
        ax.set_xlabel('Actual query budget')
        ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Mean task grid-maximum error')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    for ext in ['png','pdf']:
        fig.savefig(OUT/f'matched_repetitions.{ext}', dpi=180)
    plt.close(fig)

    for method in ['fixed', 'guided', 'oracle']:
        fig, axes = plt.subplots(2, 2, figsize=(8.8, 6), sharex=True, sharey='row')
        for i, family in enumerate(FAMILIES):
            for j, level in enumerate([.02, .08]):
                for allocation, color in zip(['first', 'last', 'balanced'], ['#196e90','#b36d28','#8556a5']):
                    rr = sorted([r for r in rows if r['regime']=='repeated' and r['family']==family
                        and r['method']==method and r['noise_std']==level and
                        (r['allocation']==allocation or r['budget']==3)], key=lambda r:r['budget'])
                    if not rr:
                        continue
                    axes[i,j].errorbar([r['budget'] for r in rr], [r['mean_grid_sup'] for r in rr],
                        yerr=[r['seed_sd_grid_sup'] for r in rr], fmt='o-', capsize=3,
                        color=color, label={'first':'Repeat first cue','last':'Repeat final query',
                                          'balanced':'Repeat all three stages'}[allocation])
                axes[i,j].set_title(f'{family.capitalize()}, noise SD {level:g}')
                axes[i,j].set_xticks(BUDGETS)
                axes[i,j].grid(alpha=.2)
                axes[i,j].spines[['top','right']].set_visible(False)
        axes[0,0].legend(fontsize=8)
        for ax in axes[:,0]:
            ax.set_ylabel('Mean task grid-maximum error')
        for ax in axes[1]:
            ax.set_xlabel('Actual query budget')
        title = {'fixed':'Fixed queries', 'guided':'Guided agent', 'oracle':'Prescribed query rules'}[method]
        fig.suptitle(title + ': repetitions with frozen trained weights', weight='bold')
        fig.tight_layout(rect=(0,0,1,.96))
        for ext in ['png', 'pdf']:
            fig.savefig(OUT/f'repetition_{method}.{ext}', dpi=180)
        plt.close(fig)


def inspect_policies():
    """Query-only diagnostics on the same 512 tasks and eight noise draws."""
    diagnostics = []
    for completed in sorted((OUT/'training').glob('*.json')):
        path = OUT/'models'/f'{completed.stem}.pt'
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved.get('regime') == 'trained_repeat':
            continue
        family, method, budget = saved['family'], saved['method'], saved['budget']
        level, seed, config = saved['noise_std'], saved['seed'], saved['config']
        model = BudgetLearner(method, budget)
        model.load_state_dict(saved['state_dict'])
        model.eval()
        latent, normal = data(config['test_tasks'], config['repeats'])
        z = latent.repeat(config['repeats'], 1)
        errors = level*normal[:, :, :budget].reshape(-1, budget)
        all_x, all_y, all_a = [], [], []
        with torch.no_grad():
            for start in range(0, len(z), 64):
                task = Tasks(family, z[start:start+64], config['depth'], config['delta'])
                access = NoisyAccess(task, errors[start:start+64])
                model.collect(access, task.batch)
                x, y = access.trace()
                all_x.append(x.numpy())
                all_y.append(y.numpy())
                all_a.append(task.address.numpy())
        xx, yy, aa = map(np.concatenate, [all_x, all_y, all_a])
        dist = np.abs(xx-aa[:, None])
        first_hit = dist[:, :3].min(1) < config['delta']
        any_hit = dist.min(1) < config['delta']
        missed = ~first_hit
        record = dict(family=family, method=method, budget=budget, noise_std=level, seed=seed,
            mean_abs_address_error_by_stage=dist.mean(0).tolist(),
            mean_signed_address_error_by_stage=(xx-aa[:, None]).mean(0).tolist(),
            moving_hit_rate_by_stage=(dist<config['delta']).mean(0).tolist(),
            first_three_hit_rate=float(first_hit.mean()), any_hit_rate=float(any_hit.mean()),
            fraction_rollouts_rescued=float((missed & any_hit).mean()),
            fraction_initial_misses_rescued=float(any_hit[missed].mean()) if missed.any() else None,
            mean_initial_closest_distance=float(dist[:, :3].min(1).mean()),
            mean_final_closest_distance=float(dist.min(1).mean()),
            std_of_noise_averaged_locations_across_tasks=xx.reshape(config['repeats'], -1, budget).mean(0).std(0).tolist())
        diagnostics.append(record)
        if family=='value' and method=='guided' and budget in [EXAMPLE_BUDGET,6] and level==.02:
            (OUT/'trajectories').mkdir(exist_ok=True)
            np.savez_compressed(OUT/'trajectories'/f'{path.stem}.npz',
                locations=xx.reshape(config['repeats'],-1,budget),
                responses=yy.reshape(config['repeats'],-1,budget), latent=latent.numpy())
    write_json(OUT/'policy_diagnostics.json', diagnostics)
    print('Inspected query policies:', len(diagnostics), flush=True)


def plot_example_queries():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path = OUT/f'trajectories/value_guided_n{EXAMPLE_BUDGET}_seed0_noise0p02.npz'
    if not path.exists():
        return
    with np.load(path) as saved:
        xx, yy, latent = saved['locations'][0], saved['responses'][0], saved['latent']
    task = Tasks('value', torch.tensor(latent[:4]), 4, .04)
    grid = torch.linspace(2/3, 1, 401).expand(4, -1)
    truth = task.values(grid).numpy()
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.8), sharex=True, sharey=True)
    for i, ax in enumerate(axes.flat):
        ax.plot(grid[i], truth[i], color='#8a969c', lw=2, label='Target function')
        ax.axvline(float(task.address[i]), color='#8a969c', ls=':', alpha=.7)
        colors = ['#196e90','#8556a5','#be7b2e','#9e91b4']
        for j, color in zip(range(2,EXAMPLE_BUDGET), colors):
            ax.scatter(xx[i,j], yy[i,j], color=color, s=32, zorder=4)
            ax.annotate(str(j+1), (xx[i,j],yy[i,j]), xytext=(4,6), textcoords='offset points',
                        fontsize=9, color=color, weight='bold')
        ax.set_title(f'Test task {i+1}; center {float(task.address[i]):.3f}', fontsize=10)
        ax.set_xlim(2/3-.01,1.01)
        ax.set_ylim(-.09,1.08)
        ax.grid(alpha=.15)
        ax.spines[['top','right']].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel('Query location')
    fig.supylabel('Function value / observed response', x=.01, fontsize=10)
    fig.suptitle('Guided agent: one extra query can recover a missed moving hat', weight='bold')
    fig.text(.5,.015,f'First four test tasks, seed 0, {EXAMPLE_BUDGET} queries, noise SD .02. Numbers label actual queries 3-{EXAMPLE_BUDGET}.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(.025,.04,1,.95))
    for ext in ['png','pdf']:
        fig.savefig(OUT/f'query_examples.{ext}', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['check','train','train-repeat','repeat','summarize','inspect'], required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0,1,2])
    parser.add_argument('--budgets', type=int, nargs='+', default=BUDGETS)
    parser.add_argument('--levels', type=float, nargs='+', default=LEVELS)
    parser.add_argument('--methods', nargs='+', default=METHODS)
    parser.add_argument('--allocations', choices=['balanced','first','last'], nargs='+', default=['balanced'])
    parser.add_argument('--families', nargs='+', default=FAMILIES)
    parser.add_argument('--no-summary', action='store_true',
                        help='Skip summary writing when running disjoint jobs concurrently.')
    args = parser.parse_args()
    for folder in ['rows','models','histories','training','per_task','examples']:
        (OUT/folder).mkdir(parents=True, exist_ok=True)
    if args.mode == 'summarize':
        summarize()
        return
    if args.mode == 'inspect':
        inspect_policies()
        plot_example_queries()
        return
    config = json.loads((ROOT/'results/config.json').read_text())
    config['original_pilot_query_budget'] = config.pop('queries', 3)
    config.update(steps=args.steps, seeds=args.seeds, repeats=8, max_queries=MAX_QUERIES,
                  budgets=args.budgets, noise_levels=args.levels, methods=args.methods,
                  families=args.families, shared_query_map=True,
                  fixed_history_slots=MAX_QUERIES, decoder_width_adaptive=64,
                  decoder_width_grid=72, task_seed=20261006, noise_seed_first3=284001,
                  noise_seed_extra9=485001, noise_seed_extra2=485002,
                  validation_noise_repetitions=4, validation_task_seed=911,
                  validation_noise_first3_seed=184001, validation_noise_extra9_seed=385001,
                  validation_noise_extra2_seed=385002, training_task_seed_base=60000,
                  training_noise_seed_base=98000, query_pretraining_task_seed_base=33000,
                  query_pretraining_noise_seed_base=43000,
                  balanced_remainder_order='earlier stages first')
    if args.mode == 'check':
        check(config)
        return
    if args.mode == 'train-repeat':
        # A focused matched-training control for the noisy value tasks.
        jobs = [(family, method, budget, seed, level, config, allocation)
                for seed in args.seeds for level in args.levels for budget in args.budgets
                for family in args.families for method in args.methods for allocation in args.allocations]
        assert all(j[1]=='guided' and j[2] in BUDGETS[1:] for j in jobs)
        pending = []
        for job in jobs:
            key = f'repeated_{job[0]}_{job[1]}_n{job[2]}_seed{job[3]}_noise{level_key(job[4])}_{job[6]}'
            if (OUT/'training'/f'{key}.json').exists():
                saved = torch.load(OUT/'models'/f'{key}.pt', map_location='cpu', weights_only=False)
                assert saved['config']['steps'] == config['steps'], 'Existing run uses a different training budget'
            else:
                pending.append(job)
        jobs = pending
        print(f'Training {len(jobs)} matched repetition controls', flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(train_one, job) for job in jobs]
            for future in as_completed(futures):
                row = future.result()
                print(f'trained repetitions {row["family"]} N={row["budget"]} '
                      f'seed={row["seed"]} eta={row["noise_std"]:g} {row["allocation"]}: '
                      f'error={row["mean_grid_sup"]:.4f}, {row["training_seconds"]:.1f}s', flush=True)
    elif args.mode == 'train':
        # Store each run's full config in its checkpoint; this file describes
        # the last requested batch of jobs. Default arguments reproduce the study.
        write_json(OUT/'config.json', config)
        jobs = [(family, method, budget, seed, level, config)
                for seed in args.seeds for level in args.levels for budget in args.budgets
                for family in args.families for method in args.methods]
        pending = []
        for job in jobs:
            family, method, budget, seed, level, _ = job
            key = f'{family}_{method}_n{budget}_seed{seed}_noise{level_key(level)}'
            path = OUT/'training'/f'{key}.json'
            if path.exists():
                saved = torch.load(OUT/'models'/f'{key}.pt', map_location='cpu', weights_only=False)
                assert saved['config']['steps'] == config['steps'], 'Existing run uses a different training budget'
            else:
                pending.append(job)
        print(f'Training {len(pending)} models on {args.workers} workers', flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(train_one, job) for job in pending]
            for future in as_completed(futures):
                row = future.result()
                print(f'trained {row["family"]} {row["method"]} N={row["budget"]} '
                      f'seed={row["seed"]} eta={row["noise_std"]:g}: '
                      f'error={row["mean_grid_sup"]:.4f}, hit={row["mean_any_moving_hit"]:.1%}, '
                      f'{row["training_seconds"]:.1f}s', flush=True)
    else:
        repeat_sweep(config)
    if not args.no_summary:
        summarize()


if __name__ == '__main__':
    main()
