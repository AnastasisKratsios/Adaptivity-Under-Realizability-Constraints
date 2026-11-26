"""Actual sequential querying and learned reconstruction with a fixed tent map.

The learner receives only (query location, observed response) pairs. Task
parameters are owned by the simulator and used for supervised losses/evaluation.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'.deps'))
sys.path.insert(1, str(ROOT.parent/'tent_pilot'/'.deps'))
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.mplconfig'))

import argparse
import base64
import copy
import csv
import json
import time
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def tent(t, depth=4):
    for _ in range(depth):
        t = 2 * torch.minimum(t, 1-t)
    return t


def hat(x, center, delta):
    return torch.relu(1 - torch.abs(x-center)/delta)


class Tasks:
    """Simulator; task parameters are never passed into the learner."""
    def __init__(self, family, latent, depth=4, delta=.04):
        self.family, self.latent = family, latent
        self.depth, self.delta = depth, delta
        self.batch = len(latent)
        if family in ('value', 'value_linear'):
            self.c0 = 2/3 + latent[:, 0]/3
            self.c1 = latent[:, 1]
            self.address = self.c0
            self.amplitude = self.c1 if family == 'value_linear' else tent(self.c1, depth)
        else:
            self.c0, self.c1 = latent[:, 0], latent[:, 1]
            if family == 'address_linear':
                self.address = 2/3 + self.c0/3
            else:
                self.address = 2/3 + tent(tent(self.c0, 1), depth)/3
            self.amplitude = (latent[:, 2] > .5).float()
        self.calls = 0

    def values(self, x):
        """Label evaluation. Does not consume inference query budget."""
        vector = x.ndim == 1
        if vector:
            x = x[:, None]
        ans = self.c0[:, None]*hat(x, 0., self.delta)
        ans = ans + self.c1[:, None]*hat(x, .25, self.delta)
        ans = ans + self.amplitude[:, None]*hat(x, self.address[:, None], self.delta)
        return ans[:, 0] if vector else ans

    def query(self, x):
        assert x.shape == (self.batch,)
        self.calls += 1
        assert self.calls <= 3, 'Inference query budget exceeded'
        return self.values(x)


def mlp(ninput, width, nhidden):
    layers = []
    for _ in range(nhidden):
        layers += [nn.Linear(ninput, width), nn.ReLU()]
        ninput = width
    layers += [nn.Linear(ninput, 1)]
    return nn.Sequential(*layers)


class Learner(nn.Module):
    def __init__(self, method, family, depth=4):
        super().__init__()
        self.method, self.family, self.depth = method, family, depth
        self.exploration_std = 0.
        self.exploration_rng = torch.Generator().manual_seed(85000)
        # Extra fixed-predictor width matches the total learned agent budget.
        self.predictor_width = 73 if method == 'fixed' else 64
        self.decoder = mlp(7, self.predictor_width, 3)
        if method in ('adaptive', 'guided'):
            self.q2 = mlp(2, 32, 2)
            self.q3 = mlp(4, 32, 2)
            # A common constant initial protocol, not a pointer-copy policy.
            for q in (self.q2, self.q3):
                nn.init.zeros_(q[-1].weight)
                nn.init.zeros_(q[-1].bias)
        elif method == 'fixed':
            # Learned once across tasks, constant at inference.
            self.locations = nn.Parameter(torch.tensor([.25, 5/6]))

    def collect(self, query, batch):
        """Only the query callable and batch size enter interaction."""
        x1 = torch.zeros(batch)
        y1 = query(x1)
        c1 = torch.stack((x1, y1), dim=1)
        if self.method in ('adaptive', 'guided'):
            x2 = torch.clamp(.25 + self.q2(2*c1-1).squeeze(1), 0, 1)
        elif self.method == 'fixed':
            x2 = torch.clamp(self.locations[0], 0, 1).expand(batch)
        else:
            x2 = torch.full((batch,), .25)
        y2 = query(x2)
        c2 = torch.cat((c1, torch.stack((x2, y2), dim=1)), dim=1)
        if self.method in ('adaptive', 'guided'):
            x3 = torch.clamp(5/6 + self.q3(2*c2-1).squeeze(1), 0, 1)
        elif self.method == 'fixed':
            x3 = torch.clamp(self.locations[1], 0, 1).expand(batch)
        elif self.family in ('value', 'value_linear'):
            x3 = y1
        elif self.family == 'address_linear':
            x3 = 2/3 + y1/3
        else:
            # Oracle query rule uses only observed s1 and the known g_K.
            x3 = 2/3 + tent(tent(y1, 1), self.depth)/3
        if self.training and self.exploration_std > 0:
            noise = torch.randn(batch,generator=self.exploration_rng)*self.exploration_std
            x3 = torch.clamp(x3+noise,0,1)
        y3 = query(x3)
        return torch.cat((c2, torch.stack((x3,y3), dim=1)), dim=1)

    def reconstruct(self, context, x):
        b, n = x.shape
        c = context[:, None, :].expand(b, n, 6)
        features = torch.cat((c, x[:, :, None]), dim=2)
        return self.decoder(2*features.reshape(-1,7)-1).reshape(b,n)


def training_points(tasks, rng):
    b = tasks.batch
    # Supervised targets include peaks so a narrow spike cannot be ignored.
    # These locations never enter the query maps; context is collected first.
    random = torch.rand(b, 24, generator=rng)
    static = torch.tensor([0., .01, .03, .21, .23, .25, .27, .29]).expand(b,-1)
    offsets = torch.linspace(-1.5,1.5,9)*tasks.delta
    moving = torch.clamp(tasks.address[:,None]+offsets,0,1)
    return torch.cat((random, static, moving),dim=1)


def evaluation_points(tasks, ngrid=257):
    b = tasks.batch
    grid = torch.linspace(0,1,ngrid).expand(b,-1)
    peaks = torch.stack((torch.zeros(b),torch.full((b,),.25),tasks.address),dim=1)
    edges = torch.clamp(tasks.address[:,None]+tasks.delta*torch.tensor([[-1.,-.5,.5,1.]]),0,1)
    return torch.cat((grid,peaks,edges),dim=1)


def evaluate(model, family, latent, config, ngrid=257, keep_examples=False):
    result = {k:[] for k in ['grid_sup','grid_mse','moving_peak_error','static_peak_error',
                             'q2_static_hit','any_moving_hit','q3_moving_hit','q3_address_error']}
    examples = []
    model.eval()
    with torch.no_grad():
        for start in range(0,len(latent),32):
            task = Tasks(family, latent[start:start+32], config['depth'], config['delta'])
            context = model.collect(task.query,task.batch)
            assert task.calls == 3
            x = evaluation_points(task,ngrid)
            pred, truth = model.reconstruct(context,x), task.values(x)
            err = torch.abs(pred-truth)
            query_distance = torch.abs(context[:,[0,2,4]]-task.address[:,None])
            vals = {'grid_sup':err.max(1).values, 'grid_mse':(err[:,:ngrid]**2).mean(1),
                    'moving_peak_error':err[:,ngrid+2],
                    'static_peak_error':err[:,ngrid:ngrid+2].mean(1),
                    'q2_static_hit':(torch.abs(context[:,2]-.25)<config['delta']).float(),
                    'any_moving_hit':(query_distance.min(1).values<config['delta']).float(),
                    'q3_moving_hit':(query_distance[:,2]<config['delta']).float(),
                    'q3_address_error':query_distance[:,2]}
            for key,value in vals.items():
                result[key].append(value.numpy())
            if keep_examples:
                for i in range(min(task.batch,max(0,4-len(examples)))):
                    examples.append({'latent':task.latent[i].tolist(),'address':float(task.address[i]),
                        'amplitude':float(task.amplitude[i]),'context':context[i].tolist(),
                        'x':x[i,:ngrid].tolist(),'truth':truth[i,:ngrid].tolist(),
                        'prediction':pred[i,:ngrid].tolist()})
    arrays = {k:np.concatenate(v) for k,v in result.items()}
    summary = {f'mean_{k}':float(v.mean()) for k,v in arrays.items()}
    summary.update({'p95_grid_sup':float(np.quantile(arrays['grid_sup'],.95)),
                    'max_grid_sup':float(arrays['grid_sup'].max())})
    model.train()
    return summary, examples, arrays


def pretrain_queries(model, family, config, seed):
    """Explicit teacher-supervised control, only used for method='guided'."""
    rng = torch.Generator().manual_seed(33000+seed)
    params = list(model.q2.parameters())+list(model.q3.parameters())
    optimizer = torch.optim.Adam(params,lr=1e-3)
    for _ in range(config['query_pretrain_steps']):
        task = Tasks(family,torch.rand(128,3,generator=rng),config['depth'],config['delta'])
        context = model.collect(task.query,task.batch)
        loss = ((context[:,2]-.25)**2).mean()+((context[:,4]-task.address)**2).mean()
        optimizer.zero_grad();loss.backward();optimizer.step()


def train_one(method,family,seed,config,out):
    torch.manual_seed(4200+seed)
    model = Learner(method,family,config['depth'])
    model.exploration_rng.manual_seed(85000+seed)
    if method == 'guided':
        pretrain_queries(model,family,config,seed)
    parameter_count = sum(p.numel() for p in model.parameters())
    rng = torch.Generator().manual_seed(60000+seed)
    validation = torch.rand(config['validation_tasks'],3,generator=torch.Generator().manual_seed(911))
    test = torch.rand(config['test_tasks'],3,generator=torch.Generator().manual_seed(20261006))
    query_params=[]
    if method in ('adaptive','guided'):
        query_params=list(model.q2.parameters())+list(model.q3.parameters())
    elif method=='fixed':
        query_params=[model.locations]
    groups=[{'params':model.decoder.parameters(),'lr':1e-3}]
    if query_params:
        groups.append({'params':query_params,'lr':3e-4})
    opt=torch.optim.Adam(groups)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=config['steps'],eta_min=3e-5)
    history=[];best_score=float('inf');best_state=None;best_step=0
    started=time.perf_counter()
    # Uniformly shared decoder warmup: query maps remain at their initial policies.
    for step in range(config['steps']+1):
        if step%config['validate_every']==0 or step==config['steps']:
            val,_,_=evaluate(model,family,validation,config,ngrid=129)
            history.append({'step':step,**val})
            score=val['mean_grid_sup']
            if score<best_score:
                best_score,best_step=score,step
                best_state=copy.deepcopy(model.state_dict())
            print(f'{family:7} {method:8} seed={seed} step={step:5} '
                  f'val sup={score:.3f} hits={val["mean_q3_moving_hit"]:.1%} '
                  f'static={val["mean_q2_static_hit"]:.1%} time={time.perf_counter()-started:.1f}s',flush=True)
        if step==config['steps']:
            break
        task=Tasks(family,torch.rand(config['batch_tasks'],3,generator=rng),config['depth'],config['delta'])
        model.exploration_std = config.get('query_noise_start',0.)*max(0.,1-step/(.8*config['steps']))
        context=model.collect(task.query,task.batch)
        assert task.calls==3
        x=training_points(task,rng)
        pred=model.reconstruct(context,x)
        target=task.values(x).detach()
        squared=(pred-target)**2
        # Emphasize spatial error while retaining a smooth average component.
        loss=.5*squared.mean()+.5*squared.topk(4,dim=1).values.mean()
        opt.zero_grad();loss.backward()
        if step<config['decoder_warmup_steps']:
            for p in query_params:
                p.grad=None
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        opt.step();scheduler.step()
    model.load_state_dict(best_state)
    metrics,examples,arrays=evaluate(model,family,test,config,keep_examples=True)
    key=f'{family}_{method}_seed{seed}'
    torch.save({'state_dict':best_state,'method':method,'family':family,'config':config},out/'models'/f'{key}.pt')
    write_json(out/'histories'/f'{key}.json',history)
    write_json(out/'examples'/f'{key}.json',examples)
    np.savez(out/'per_task'/f'{key}.npz',**arrays)
    row={'family':family,'method':method,'seed':seed,'parameters':parameter_count,
         'decoder_parameters':sum(p.numel() for p in model.decoder.parameters()),
         'query_parameters':parameter_count-sum(p.numel() for p in model.decoder.parameters()),
         'best_step':best_step,'training_seconds':time.perf_counter()-started,**metrics}
    return row


def checks(config):
    torch.manual_seed(7)
    latent=torch.rand(12,3)
    results={}
    for family in ('value','address'):
        t=Tasks(family,latent,config['depth'],config['delta'])
        oracle=Learner('oracle',family,config['depth'])
        c=oracle.collect(t.query,t.batch)
        assert t.calls==3
        assert torch.allclose(c[:,1],t.c0) and torch.allclose(c[:,3],t.c1)
        assert torch.allclose(c[:,4],t.address,atol=1e-6)
        assert torch.allclose(c[:,5],t.amplitude,atol=1e-5)
        # Interaction and decoder are both differentiable during training.
        task=Tasks(family,latent,config['depth'],config['delta'])
        agent=Learner('adaptive',family,config['depth'])
        c=agent.collect(task.query,task.batch)
        x=evaluation_points(task,33)
        loss=((agent.reconstruct(c,x)-task.values(x).detach())**2).mean()
        loss.backward()
        grad2=sum(float(p.grad.abs().sum()) for p in agent.q2.parameters() if p.grad is not None)
        grad3=sum(float(p.grad.abs().sum()) for p in agent.q3.parameters() if p.grad is not None)
        assert grad2>0 and grad3>0
        results[family]={'oracle_context_verified':True,'query_calls':3,
                         'q2_gradient_L1':grad2,'q3_gradient_L1':grad3}
    # An unqueried bit cannot affect the learner's context or prediction.
    agent=Learner('fixed','address',config['depth'])
    with torch.no_grad():agent.locations.copy_(torch.tensor([.25,.5]))
    z=torch.rand(12,3);z0=z.clone();z1=z.clone();z0[:,2]=0;z1[:,2]=1
    ta=Tasks('address',z0,config['depth'],config['delta'])
    tb=Tasks('address',z1,config['depth'],config['delta'])
    ca,cb=agent.collect(ta.query,12),agent.collect(tb.query,12)
    assert torch.equal(ca,cb)
    xx=torch.linspace(0,1,31).expand(12,-1)
    assert torch.equal(agent.reconstruct(ca,xx),agent.reconstruct(cb,xx))
    a=Learner('adaptive','value');f=Learner('fixed','value')
    counts={k:sum(p.numel() for p in v.parameters()) for k,v in [('adaptive',a),('fixed',f)]}
    assert abs(counts['fixed']/counts['adaptive']-1)<.02
    results.update({'hidden_bit_nonleakage':True,'parameter_counts':counts})
    return results


def summarize(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    config=json.loads((out/'config.json').read_text())
    rows=json.loads((out/'results.json').read_text())
    methods=[m for m in ['fixed','adaptive','guided','oracle'] if any(r['method']==m for r in rows)]
    families=[f for f in ['value','address'] if any(r['family']==f for r in rows)]
    labels={'fixed':'Fixed queries','adaptive':'Learned queries','guided':'Guided + joint','oracle':'Exact query rules'}
    colors={'fixed':'#727e88','adaptive':'#b24a25','guided':'#8556a5','oracle':'#196e90'}
    fig,axes=plt.subplots(2,len(families),figsize=(6.4*len(families),7),squeeze=False)
    for j,family in enumerate(families):
        for row,metric in [(0,'mean_grid_sup'),(1,'mean_q3_moving_hit')]:
            av,sd=[],[]
            for m in methods:
                vv=[r[metric] for r in rows if r['family']==family and r['method']==m]
                av.append(np.mean(vv) if vv else np.nan)
                sd.append(np.std(vv,ddof=1) if len(vv)>1 else 0)
            axes[row,j].bar(np.arange(len(methods)),av,yerr=sd,color=[colors[m] for m in methods],capsize=4)
            axes[row,j].set_xticks(np.arange(len(methods)),[labels[m] for m in methods],rotation=12)
            axes[row,j].grid(axis='y',alpha=.2);axes[row,j].set_axisbelow(True)
            axes[row,j].spines[['top','right']].set_visible(False)
        axes[0,j].set_title(f'{family.capitalize()} task; fixed g_{config["depth"]}',weight='bold')
        axes[1,j].set_ylim(0,1.07)
    axes[0,0].set_ylabel('Mean task reconstruction error\n(grid maximum; lower is better)')
    axes[1,0].set_ylabel('Final query hit rate\n(higher is better)')
    fig.suptitle('Learned query maps and learned reconstruction',weight='bold',fontsize=15)
    fig.text(.5,.005,'Three actual observations per task. Query maps see only prior (location, response) pairs. '
             'Bars: seed means; whiskers: seed SD.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.95))
    fig.savefig(out/'agentic_overview.png',dpi=180);fig.savefig(out/'agentic_overview.pdf');plt.close(fig)
    # Select by task identity/amplitude only, never by a model's performance.
    fig,axes=plt.subplots(len(families),len(methods),figsize=(4*len(methods),3.4*len(families)),squeeze=False)
    for i,family in enumerate(families):
        for j,method in enumerate(methods):
            path=out/'examples'/f'{family}_{method}_seed0.json'
            if not path.exists():continue
            samples=json.loads(path.read_text())
            ex=next((e for e in samples if e['amplitude']>.5),samples[0]) if family=='address' else samples[0]
            ax=axes[i,j];ax.plot(ex['x'],ex['truth'],color='#222',lw=2,label='True task')
            ax.plot(ex['x'],ex['prediction'],color=colors[method],lw=1.6,label='Neural reconstruction')
            c=ex['context'];ax.scatter(c[::2],c[1::2],s=35,color=colors[method],marker='x',label='Actual queries')
            for n,(qx,qy) in enumerate(zip(c[::2],c[1::2]),1):
                ax.annotate(str(n),(qx,qy),xytext=(3,5),textcoords='offset points',fontsize=8)
            ax.set_title(f'{family}: {labels[method]}',fontsize=10)
            ax.set_ylim(-.12,1.12);ax.grid(alpha=.15);ax.set_xlabel('x')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Actual query trajectories and reconstructed functions on an unseen task',weight='bold')
    fig.tight_layout();fig.savefig(out/'agentic_examples.png',dpi=180);fig.savefig(out/'agentic_examples.pdf');plt.close(fig)
    image_uri=lambda name:'data:image/png;base64,'+base64.b64encode((out/name).read_bytes()).decode()
    body=[]
    for family in families:
        for method in methods:
            rr=[r for r in rows if r['family']==family and r['method']==method]
            if not rr:continue
            avg=lambda k:np.mean([r[k] for r in rr])
            body.append(f'<tr><td>{family}</td><td>{labels[method]}</td><td>{len(rr)}</td>'
                f'<td>{rr[0]["parameters"]:,}</td><td>{avg("mean_grid_sup"):.3f}</td>'
                f'<td>{avg("mean_moving_peak_error"):.3f}</td><td>{avg("mean_q3_moving_hit"):.1%}</td>'
                f'<td>{avg("mean_q2_static_hit"):.1%}</td></tr>')
    text=f'''<!doctype html><html><meta charset="utf-8"><title>Learned agentic pilot</title>
    <style>body{{font:16px/1.55 system-ui;max-width:1200px;margin:35px auto;padding:0 24px;color:#202b33}}
    img{{max-width:100%}}table{{border-collapse:collapse;width:100%;font-size:14px}}
    th,td{{padding:8px;border-bottom:1px solid #ddd;text-align:right}}th{{background:#edf3f6}}
    .note{{background:#edf3f6;padding:16px 20px;border-left:4px solid #196e90}}</style>
    <h1>Learned query maps and learned reconstruction</h1>
    <p>This experiment trains a sequential learner on the pointed-value and address-spike
    task families, keeping g_K=tau composed K times fixed at K={config['depth']} throughout.</p>
    <div class="note">At inference every learner makes exactly three actual calls to its task.
    The adaptive learner's second and third locations are neural functions of its observed
    history. A separate neural network reconstructs f(x) from the resulting six context entries
    and x. No task parameters or exact reconstruction formula are supplied to that network.</div>
    <img src="{image_uri('agentic_overview.png')}" alt="Reconstruction and query-hit comparison">
    <h2>Models and information flow</h2>
    <p>Write h_a(x)=max(1-|x-a|/delta,0). The value tasks are
    f(x)=a h_0(x)+t h_1/4(x)+g_K(t) h_a(x), with a in [2/3,1]. The address tasks are
    f(x)=s1 h_0(x)+s2 h_1/4(x)+beta h_a(x), with
    a=2/3+g_K(tau(s1))/3 and beta in {{0,1}}. The latter retains the additional
    cheap fold tau from the manuscript. All latent scalar coefficients are sampled uniformly;
    the bit is balanced in distribution.</p>
    <p>The first query is fixed at zero. The agent learns q2(x1,y1), then observes y2=f(q2),
    learns q3(x1,y1,x2,y2), and observes y3=f(q3). Only then is the context passed with a target
    location x to the decoder F(context,x). The query maps do not receive x, the true address,
    the hidden bit, g_K(t), or any latent task parameter. Context locations and responses are
    both retained. Query outputs are clipped to [0,1].</p>
    <p>Query maps have two ReLU hidden layers of width 32. The adaptive decoder has three hidden
    layers of width 64. The fixed-query baseline learns two globally constant locations and uses
    width 73 in its decoder to match total parameter counts within 2% (11,464 versus 11,331).
    The exact-query control uses the same width-64 learned decoder and evaluates the known query
    rule from observed context. Consequently it is a query-selection control, not an exact
    reconstruction oracle.</p>
    <p>The guided condition first trains the query maps for {config['query_pretrain_steps']} updates
    against the desired static location and true moving address, then performs joint reconstruction
    training. This is explicitly additional training supervision. The ordinary learned-query
    condition receives reconstruction supervision only. All predictions at test time use actual
    collected context, with no teacher forcing.</p>
    <h2>Training and evaluation</h2>
    <p>Joint training uses {config['steps']:,} updates, batches of {config['batch_tasks']} freshly
    generated tasks, and the same task stream across methods within a seed. The first
    {config['decoder_warmup_steps']} updates hold query parameters fixed to warm up the decoder.
    Gradients subsequently pass through query maps, the differentiable task simulator, and the
    decoder. This assumes simulator derivatives during training; inference observes function
    values only. The loss combines average squared error and the four largest sampled spatial
    squared errors equally. Target points include random locations and spike neighborhoods;
    these supervised target locations never enter the query maps.</p>
    <p>Training-only Gaussian exploration of the third query starts with standard deviation
    {config.get('query_noise_start',0.)} and decays linearly to zero after 80% of training.
    It is disabled during validation and test. When nonzero, the same exploration schedule
    is applied to all compared methods; the actual perturbed location is recorded in context.</p>
    <p>Validation uses {config['validation_tasks']} fixed tasks and selects the checkpoint with
    lowest mean task grid-maximum error. Independent evaluation uses {config['test_tasks']} tasks
    with 257 uniform spatial points plus static and moving centers and moving-hat edges.
    The maximum on this augmented grid approximates a spatial supremum, not a certified continuous
    or worst-task bound. Hat radius delta={config['delta']}. All measurements are noiseless.</p>
    <table><tr><th>Family</th><th>Method</th><th>Seeds</th><th>Parameters</th><th>Mean grid max error</th>
    <th>Moving peak error</th><th>Final query hits</th><th>Static query hits</th></tr>{''.join(body)}</table>
    <img src="{image_uri('agentic_examples.png')}" alt="Actual query trajectories">
    <p>Illustrations use the first held-out value task and the first positive-bit address task
    among the saved examples, consistently across methods. They are not selected by prediction error.</p>
    <h2>Interpretation limits</h2>
    <p>The fixed baseline optimizes two constant queries with the initial query held at zero;
    it does not exhaust all fixed-context algorithms. The experiment trains a finite-budget
    neural system; failure of training is not an expressivity lower bound. Exact query rules
    and supervised query pretraining are controls, not evidence that query discovery is automatic.
    The count match concerns total trainable parameters, not identical FLOPs or the manuscript's
    maximum-per-component convention. Only one tent depth and one query budget are studied.</p>
    <h2>Reproducibility</h2><p>Source: agentic.py. Configuration and raw results: config.json,
    results.json, results.csv. Each saved model has a training history, four complete held-out
    query traces, and per-task test metrics. checks.json verifies the actual query budget,
    gradients to both query maps, oracle observation identities, and nonleakage of an unqueried bit.</p>
    </html>'''
    (out/'report.html').write_text(text,encoding='utf-8')
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('Report:',out/'report.html',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='results')
    parser.add_argument('--steps',type=int,default=5000)
    parser.add_argument('--seeds',type=int,default=3)
    parser.add_argument('--families',nargs='+',default=['value','address'])
    parser.add_argument('--methods',nargs='+',default=['fixed','adaptive','guided','oracle'])
    parser.add_argument('--depth',type=int,default=4)
    parser.add_argument('--query-pretrain-steps',type=int,default=1500)
    parser.add_argument('--query-noise',type=float,default=0.)
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--summarize-only',action='store_true')
    args=parser.parse_args()
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    for d in ['models','histories','examples','per_task']:(out/d).mkdir(exist_ok=True)
    if args.summarize_only:
        summarize(out);return
    config={'depth':args.depth,'delta':.04,'queries':3,'steps':args.steps,'batch_tasks':32,
            'seeds':list(range(args.seeds)),'validation_tasks':128,'test_tasks':512,
            'validate_every':max(250,args.steps//5),'decoder_warmup_steps':250,
            'query_pretrain_steps':args.query_pretrain_steps,'families':args.families,
            'query_noise_start':args.query_noise,
            'methods':args.methods,'torch':str(torch.__version__),'numpy':np.__version__}
    write_json(out/'checks.json',checks(config));print('Interaction and gradient checks passed.',flush=True)
    if args.verify_only:return
    write_json(out/'config.json',config)
    rows=[]
    for family in args.families:
        for seed in range(args.seeds):
            for method in args.methods:
                row=train_one(method,family,seed,config,out)
                rows.append(row);write_json(out/'results.json',rows)
                print('TEST',family,method,seed,'error',round(row['mean_grid_sup'],4),
                      'hits',round(row['mean_q3_moving_hit'],4),flush=True)
    summarize(out)


if __name__=='__main__':
    main()
