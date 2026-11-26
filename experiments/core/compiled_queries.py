"""Construct the exact policies inside the tested ReLU query architecture.

This is a representability control, not a claim that training found the weights.
The decoder weights come from the independently trained exact-query reference.
"""
from agentic import *


def set_exact_query_weights(model):
    with torch.no_grad():
        for p in list(model.q2.parameters())+list(model.q3.parameters()):p.zero_()
        first,second,last=model.q3[0],model.q3[2],model.q3[4]
        if model.family=='value':
            first.weight[0,1]=.5;first.bias[0]=.5
            second.weight[0,0]=1
            last.weight[0,0]=1;last.bias[0]=-5/6
        else:
            # g_K(tau(s1)) = tau composed K+1 times, with 2^(K+1) affine pieces.
            pieces=2**(model.depth+1)
            assert pieces<=first.out_features
            for j in range(pieces):
                first.weight[j,1]=.5;first.bias[j]=.5-j/pieces
                second.weight[0,j]=pieces if j==0 else 2*pieces*(-1)**j
            last.weight[0,0]=1/3;last.bias[0]=-1/6


def main():
    out=ROOT/'results';config=json.loads((out/'config.json').read_text())
    tests=[];results=[]
    for family in ['value','address']:
        for seed in config['seeds']:
            saved=torch.load(out/'models'/f'{family}_oracle_seed{seed}.pt',weights_only=False,map_location='cpu')
            model=Learner('adaptive',family,config['depth'])
            decoder={k.removeprefix('decoder.'):v for k,v in saved['state_dict'].items() if k.startswith('decoder.')}
            model.decoder.load_state_dict(decoder);set_exact_query_weights(model);model.eval()
            u=torch.linspace(0,1,4097)
            latent=torch.stack((u,torch.full_like(u,.37),torch.ones_like(u)),dim=1)
            task=Tasks(family,latent,config['depth'],config['delta'])
            with torch.no_grad():c=model.collect(task.query,len(u))
            err=float(torch.max(torch.abs(c[:,4]-task.address)))
            static_err=float(torch.max(torch.abs(c[:,2]-.25)))
            assert err<2e-5 and static_err==0
            test=torch.rand(config['test_tasks'],3,generator=torch.Generator().manual_seed(20261006))
            metrics,_,_=evaluate(model,family,test,config)
            torch.save({'state_dict':model.state_dict(),'method':'adaptive','family':family,
                        'config':config,'query_weight_origin':'constructed exact ReLU policy',
                        'decoder_weight_origin':f'{family}_oracle_seed{seed}.pt'},
                       out/'models'/f'{family}_compiled_seed{seed}.pt')
            tests.append({'family':family,'seed':seed,'parameter_count':sum(p.numel() for p in model.parameters()),
                          'dense_query_address_max_error':err,'static_query_error':static_err,'queries':task.calls})
            results.append({'family':family,'seed':seed,**metrics})
    write_json(out/'compiled_query_checks.json',tests)
    write_json(out/'compiled_query_results.json',results)
    print('Exact policies fit the tested query architecture. Maximum address error:',
          max(r['dense_query_address_max_error'] for r in tests))


if __name__=='__main__':main()
