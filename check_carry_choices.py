"""Conservative interval check of the frozen actor on observed feature ranges; no retraining."""
import json
from collections import Counter
from itertools import product
import torch
from adaptive_carry_ppo import D, model, LEVELS

@torch.no_grad()
def check():
    torch.set_num_threads(1)
    checkpoint=torch.load(D/'actor_64.pt',map_location='cpu',weights_only=True)
    assert tuple(checkpoint['levels'])==LEVELS
    actor=model(4).eval(); actor.load_state_dict(checkpoint['actor'])
    rows=[json.loads(line) for line in (D/'train.jsonl').read_text().splitlines()]
    assert len(rows)==64 and len({r['seed'] for r in rows})==64
    x=torch.tensor([d['state'] for r in rows for d in r['choices']])
    assert x.shape[1]==12 and torch.isfinite(x).all()
    pred=actor(x).argmax(1); count=Counter(pred.tolist())
    lower=x.amin(0).double(); upper=x.amax(0).double()
    actor.double(); first,_,last=actor
    diff=last.weight[3]-last.weight[:3]; bias=last.bias[3]-last.bias[:3]
    # Split distance and XY into 8 bins each; cover the entire observed box,
    # including combinations of features that did not occur together.
    bins=torch.tensor(list(product(range(8),repeat=3)),dtype=torch.float64)
    bounds=[]
    for cls in range(3):
        lo=lower.repeat(len(bins),1); hi=upper.repeat(len(bins),1)
        width=(upper[:3]-lower[:3])/8
        lo[:,:3]=lower[:3]+bins*width;hi[:,:3]=lower[:3]+(bins+1)*width
        lo[:,3:6]=hi[:,3:6]=0;lo[:,3+cls]=hi[:,3+cls]=1
        mid=first((lo+hi)/2); radius=((hi-lo)/2)@first.weight.abs().T
        hmin=(mid-radius).tanh(); hmax=(mid+radius).tanh()
        m=hmin@diff.clamp_min(0).T+hmax@diff.clamp_max(0).T+bias
        bounds.append(m.amin(0).tolist())
    result=dict(train_scenes=len(rows),train_success=sum(r['ok'] for r in rows),actions=dict(count),
                min_features=lower.tolist(),max_features=upper.tolist(),min_margin_lower_bounds_by_class=bounds,
                fastest_throughout_training_box=min(map(min,bounds))>1e-4,
                scope='Numerical interval bound for the training feature box and each discrete shape, not unseen feature ranges. Nonpositive bounds are inconclusive.')
    (D/'choice_check.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result)

if __name__=='__main__':check()
