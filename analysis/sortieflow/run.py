from algorithms.sortieflow import evaluate as ev, planner as gl
from algorithms.sortieflow import obstacle as geom
from pathlib import Path
import time, json, csv, sys, subprocess
from collections import Counter
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
OUT=HERE/'repeat'/'cities'
def measured(fn,boxes,folder):
    timer=Counter()
    counts=Counter()
    def observe(work,controls,reasons):
        for (parent,_),reason in zip(work,reasons,strict=True):
            counts['return' if parent.returning else 'outbound']+=1
            counts['invalid' if reason else 'valid']+=1
    result=fn(observe,timer)
    n=counts['valid']+counts['invalid']
    stats=dict(candidates=n,invalid=counts['invalid'],invalid_fraction=counts['invalid']/max(1,n),
        outbound=counts['outbound'],return_candidates=counts['return'],heuristic_s=timer['heuristic_s'],calls=timer['calls'])
    (folder/'efficiency.json').write_text(json.dumps(stats))
    return result

def execute(world,folder,*args):
    return measured(lambda obs,timer:gl.execute(world,folder,*args,observe_batch=obs,score_timer=timer),world.boxes,folder)

def main():
    ev.torch.set_num_threads(2)
    assert ev.torch.cuda.is_available()
    src,pairs=ev.test_maps()
    ident=ev.read(HERE/'cities/identity.json')
    assert ev.sha(gl.WEIGHTS)==ident['model'] and ident['epoch']==14 and ident['seed']==42
    assert ev.sha(gl.WEIGHTS.parent/'ranking.npz')==ident['ranking']
    assert ident['maps']==[e['sha256'] for _,e in pairs]
    assert ev.verify_sources(ev.root,ident['files'])
    print('CUDA',ev.torch.cuda.get_device_name(),'start',time.ctime())
    with patch.object(ev,'execute',execute):
        frame=ev.run_cohort(src,pairs,OUT,gl.WEIGHTS,14,ident)
    rows=[]
    for r in frame.itertuples():
        stats=ev.read(OUT/f'city{r.count}'/str(r.seed)/'efficiency.json')
        rows.append(dict(buildings=r.count,seed=r.seed,expanded=r.expanded,planning_s=r.planning_s,**stats))
    ev.pd.DataFrame(rows).to_csv(OUT.parent/'efficiency.csv',index=False)
if __name__=='__main__':main()
