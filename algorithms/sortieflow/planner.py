"""Single-goal conditional FM extensions in a weighted best-first round-trip search."""
from pathlib import Path
import heapq,math,time,hashlib,json
import numpy as np
import torch
import jax
from .model import FixedWingFM,features,VERSION
from .model import FM_ODE_STEPS
from algorithms.common.rollout.direct_100ms import Direct100msEngine
from .inference import CommandPredictor
from . import ranking
from collections import Counter
from .data import radius_condition
from algorithms.common.constraints.batch_validation import prefix_reasons
from .turn_check import filter_extensions, radius_failures
from algorithms.common.search.roundtrip import Node,route_to,_join,_key
from algorithms.common.constraints.task_gate import DIM
from .obstacle import ObstacleEstimate
from dynamics.reference import GRAVITY

from algorithms.common.data.trajectory_io import save_result
from algorithms.common.rollout.replay import verify_replay
from algorithms.common.data.io import write
from algorithms.common.constraints.edge_validation import validate_native_trace

WEIGHTS=Path(__file__).resolve().parents[2]/'artifacts/fixed_wing_fm/best.pt'
def three_range_guides(x,aim):
    delta=aim-x[:3]
    angle=np.arctan2(delta[1],delta[0])-x[4]
    bearing=np.arctan2(np.sin(angle),np.cos(angle))
    # 16 local targets with three ranges and a target-directed option.
    lengths=np.array([15.]*5+[28.]*5+[40.]*5+[np.clip(np.linalg.norm(delta[:2]),12.,45.)])
    offsets=np.deg2rad([-12,-6,0,6,12,-24,-12,0,12,24,-36,-18,0,18,36,0])
    offsets[-1]=np.clip(bearing,-.85,.85)
    heading=x[4]+offsets
    dz=np.clip(delta[2],-lengths*.05,lengths*.05)
    pts=x[:3]+np.stack((lengths*np.cos(heading),lengths*np.sin(heading),dz),axis=1)
    if 2.<np.linalg.norm(delta)<=45. and abs(bearing)<.9:pts[-1]=aim
    return pts

guides = three_range_guides

def first_safe(tr,u,points,aims,v,engine):
    from algorithms.common.constraints.batch_validation import first_entry
    ends=tr['positions_enu'][:,:,-1,:3]
    hit=first_entry(ends,points)
    gate=first_entry(ends,aims)
    chosen=np.where((gate<hit)[:,None],aims,points)
    return prefix_reasons(tr,u,chosen,aims,v,engine)

def normalized(cmd):
    u=cmd.copy()
    u[:,:,0]/=np.deg2rad(50)
    u[:,:,1]/=np.deg2rad(np.where(cmd[:,:,1]>=0,25.,5.))
    u[:,:,2]=(cmd[:,:,2]-15)/5
    return np.clip(u,-1,1)

@torch.inference_mode()
def execute(world,folder,goal,home,budget,checkpoint=WEIGHTS,*,generator=guides,
            observe_batch=None, score_timer=None):
    assert DIM==3
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    manifest = WEIGHTS.parent/'manifest_168_6.json'
    if ck['version'] != VERSION or ck['digest'] != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError('Single-goal model or dataset mismatch')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=FixedWingFM().to(device).eval()
    model.load_state_dict(ck['model'])
    engine=Direct100msEngine(world.engine, parallel=True)
    predictor=CommandPredictor(model)
    initial=engine.initial_state(world.initial)
    if initial.shape != (29,) or engine.model.dt_s != .1:
        raise ValueError('Single-goal FM requires the full 29-state Schur 100 ms aircraft')
    root=Node(initial,engine.features(initial),None,[],False,0.)
    with np.load(WEIGHTS.parent/'ranking.npz') as data:
        table=ranking.score(np.indices(ranking.shape).reshape(6,-1).T,data['counts'],data['hits']).reshape(ranking.shape)
    result,edges=search_routes(world,root,engine,predictor,device,table,goal,home,budget,
                               generator=generator,observe_batch=observe_batch,score_timer=score_timer,epoch=ck["epoch"])
    solution=result['status']=='complete'
    if solution:
        controls=result['controls']
    planning=save_result(folder,'prediction',result)
    print(planning,flush=True)
    if not solution:return planning,None
    np.savez_compressed(folder/'guides.npz',targets=np.stack([e['guides'] for e in edges]),ticks=[e['ticks'] for e in edges])
    replay,actual=verify_replay(world.engine,world.initial,controls,goal,home,15.)
    np.savez_compressed(folder/'mjx_trace.npz',controls=controls,**actual)
    write(folder/'comparison.json',dict(planning=planning,**replay))
    return planning,replay



def search_routes(world,root,engine,predictor,device,table,goal,home,budget,*,
                  generator=guides,observe_batch=None,previous_speed=15.,prior=None,epoch=14,
                  edge_penalty=None, batch_inputs=None, batch_search=None, score_timer=None):
    """Optional cost on valid prefixes affects ranking and dominance, never the length limit."""
    estimate = ObstacleEstimate(world.boxes, three_range_guides, -GRAVITY[2])
    def order(n):
        aim=home if n.returning else goal
        pts=generator(n.feature,aim)
        if not len(world.boxes):return pts
        ix=ranking.indices(n.feature,pts,world.boxes)
        score=table[tuple(ix.T)]
        distance=np.linalg.norm(pts-aim,axis=1)
        clearance=(np.abs(pts[:,None]-world.boxes[None,:,:3])-world.boxes[None,:,3:]).max(2).min(1)
        weight=score-.013*(distance-distance.min())-1.5*(clearance<=3.)
        return pts[np.argsort(-weight,kind='stable')]
    times=Counter()
    def expand(work):
        tic=time.perf_counter()
        size=len(work)
        work=work+[work[-1]]*(32-size)
        parents=[n for n,_ in work]
        pts=np.stack([p for _,p in work])
        aims=np.stack([home if n.returning else goal for n in parents])
        x=np.stack([n.feature for n in parents])
        v=np.array([n.edges[-1]['controls'][-1,2]*5+15 if n.edges else previous_speed for n in parents])
        if batch_inputs is None:
            cond=np.stack([radius_condition(n.feature,p,n.returning,world.boxes) for n,p in work])
            f=features(*(torch.as_tensor(a,device=device,dtype=torch.float32) for a in (x,pts,v,cond)))
            start_tensor=torch.as_tensor(x,device=device,dtype=torch.float32)
            speed_tensor=torch.as_tensor(v,device=device,dtype=torch.float32)
        else:
            f,start_tensor,speed_tensor=batch_inputs(parents,pts,x,v,world.boxes,device)
        state=np.stack([n.state for n in parents])
        cmd=predictor.commands(engine,state,f,start_tensor,speed_tensor,steps=FM_ODE_STEPS)
        u=normalized(cmd)
        mid=time.perf_counter()
        states,tr=engine.simulate_batch(state,cmd)
        end=time.perf_counter()
        last,reasons=first_safe(tr,u,pts,aims,v,engine)
        filter_extensions(tr,parents,last,reasons,size)
        if prior is not None:
            for i,n in enumerate(parents[:size]):
                if n is root and not reasons[i]:
                    triple=np.stack([prior,root.feature[:3],tr['positions_enu'][i,0,-1]])
                    if radius_failures(triple[None],[3])[0]:
                        reasons[i]='turn_radius' 
        times['inference_and_input_s']+=mid-tic-predictor.rollout_s
        times['dynamics_s']+=end-mid+predictor.rollout_s
        times['safety_s']+=time.perf_counter()-end
        return states,tr,last,reasons,u,pts,parents
    if prior is None:
        expand([(root,p) for p in order(root)])
    times.clear()
    pending={}
    rejected=Counter()
    if prior is None:
        torch.manual_seed(42)
    opened=[(0,0,root)];best={(root.returning,_key(root.feature)):0.}
    ticket=attempts=expanded=0;nearest=[float(np.linalg.norm(goal-home)),None]
    start=time.perf_counter();due=start+15
    solution=None
    while opened and time.perf_counter()-start<budget:
        work=[];deferred=[];selected=[]
        while opened and len(work)+4*len(selected)<32:
            priority,_,node=heapq.heappop(opened)
            remaining=pending.pop(node,None)
            if node.cost>best[(node.returning,_key(node.feature))]+1e-8:continue
            if remaining is None:
                expanded+=1
            if batch_search is not None:
                selected.append((node,remaining,priority))
                continue
            if remaining is None:
                remaining=order(node)
            work.extend((node,p) for p in remaining[:4])
            if len(remaining)>4:deferred.append((node,remaining[4:],priority))
        if selected:
            assert generator is guides and edge_penalty is None
            work,deferred=batch_search.guides(selected,goal,home,world.boxes,table)
        for node,remaining,priority in deferred:
            pending[node]=remaining
            ticket+=1
            heapq.heappush(opened,(priority+32,ticket,node))
        if not work:continue
        states,tr,last,reasons,u,points,nodes=expand(work)
        if observe_batch is not None:
            observe_batch(work, u[:len(work)], reasons[:len(work)])
        if batch_search is not None:
            metrics=batch_search.children(engine,states,tr,last,reasons,nodes,len(work),goal,home)
        for i in range(len(work)):
            attempts+=1
            if reasons[i]:continue
            n=nodes[i];j=last[i]
            ends=tr['positions_enu'][i,:j+1,-1]
            aim=home if n.returning else goal
            if batch_search is None:
                distance=float(np.linalg.norm(ends[-1]-aim))
            else:
                distance,x,length,state_key,h=metrics[i]
            reached=distance<=2
            assert reached or np.linalg.norm(ends[-1]-points[i])<=2.
            s=states[i,j]
            if batch_search is None:
                x=engine.features(s)
                state_key=_key(x)
                ds=np.linalg.norm(np.diff(np.vstack([n.feature[:3],ends]),axis=0),axis=1)
                length=float(ds.sum())
            phase=n.returning or reached
            cost=n.cost+length
            distance_flown=cost
            if edge_penalty is not None:
                distance_flown=(n.edges[-1]['distance_flown'] if n.edges else 0.)+length
                cost+=edge_penalty(ends,ds)
            key=(phase,state_key)
            if distance_flown>3000 or (not reached and cost>=best.get(key,math.inf)-1e-9):continue
            edge=dict(controls=u[i,:j+1],trace={k:np.concatenate([a[i,:1,0],a[i,:j+1,-1]]) for k,a in tr.items()},
                      guides=points[i],ticks=int(j+1))
            if edge_penalty is not None:
                edge['distance_flown']=distance_flown
            child=Node(s,x,n,[edge],phase,cost)
            index=int(n.returning)
            if nearest[index] is None or nearest[index]>distance:nearest[index]=distance
            if n.returning and reached:
                edges=route_to(child)
                trace=_join(edges);controls=np.vstack([e['controls'] for e in edges])
                positions=trace['positions_enu']
                if radius_failures(positions[None], [len(positions)])[0]:
                    rejected.update(['turn_radius'])
                    continue
                check=validate_native_trace(trace,controls,dt_s=.1,previous_speed=previous_speed,obstacles=engine.obstacles,bounds=engine.bounds)
                if not check.valid:
                    rejected.update(check.failures);continue
                split=0 if root.returning else int(np.flatnonzero(np.linalg.norm(trace['positions_enu']-goal,axis=1)<=2)[0])
                solution=dict(trajectory=trace,controls=controls,split=split,arrival=len(controls),length_m=distance_flown)
                break
            best[key]=cost;ticket+=1
            if batch_search is None:
                if score_timer is not None:
                    before=time.perf_counter()
                h=estimate(x,phase,goal,home,24.)
                if score_timer is not None:
                    score_timer['heuristic_s']+=time.perf_counter()-before
                    score_timer['calls']+=1
            heapq.heappush(opened,(cost+1.65*h,ticket,child))
        if solution:break
        if time.perf_counter()>due:
            print('search',expanded,nearest,len(opened),flush=True);due+=15
    elapsed=time.perf_counter()-start
    result=dict(generator=generator.__name__,status='complete' if solution else 'failed',wall_s=elapsed,attempts=attempts,expanded=expanded,
        nearest_m=nearest,engine='single_goal_first_hit',timing=dict(times),rejected_home=dict(rejected),epoch=epoch,fm_samples=1,gate='xyz_2m',seed=42)
    result.update(dynamics='schur_100ms', state_size=engine.model.state_size,
                  command_dt_s=engine.model.dt_s,
                  fm_ode_steps=FM_ODE_STEPS, cuda_graph=predictor.graph is not None,
                  dynamics_groups=engine.groups)
    if solution:result.update(solution)
    else:result['reason']='wall_time_limit' if elapsed>=budget else 'open_set_exhausted'
    return result,edges if solution else []
