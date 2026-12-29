"""Distance-conditioned labels and state-only supervision up to the selected tick."""
import math
import numpy as np
import torch
from .state_flow_ops import coordinates

BANDS=((12.,18.),(24.,32.),(36.,45.))
WEIGHTS=(.30,.35,.35)


def sample(distances,epoch):
    """Match longest requests first to random, unused windows covering the sphere."""
    rng=np.random.default_rng(71426+epoch)
    n=len(distances)
    if distances.shape!=(n,30) or not np.isfinite(distances).all():
        raise ValueError('Expected finite 3D distances at 30 ticks')
    counts=np.diff(np.rint(n*np.cumsum([0,*WEIGHTS])).astype(int))
    bands=np.repeat(np.arange(3),counts)
    lo,hi=np.array(BANDS)[bands].T
    requests=rng.uniform(lo,hi)
    reach=distances.max(1)
    pool=np.argsort(-reach)
    order=np.argsort(-requests)
    available=np.searchsorted(-reach[pool],-requests[order],side='right')
    picks=np.empty(n,dtype=int)
    if np.any(available<=np.arange(n)):
        raise ValueError('Insufficient distinct trajectories covering requested distances')
    choices=rng.integers(np.arange(n),available)
    for i,j in enumerate(choices):
        pool[i],pool[j]=pool[j],pool[i]
    picks[pool]=order
    band=bands[picks]
    lo,hi=lo[picks],hi[picks]
    request=requests[picks]
    # At a band boundary, the nearest discrete state can be outside the band.
    # Redraw the distance within this window, never clamp K to an unreachable end.
    ids=np.arange(n)
    k=np.empty(n,dtype=np.int64)
    for _ in range(64):
        k[ids]=np.abs(distances[ids]-request[ids,None]).argmin(1)
        actual=distances[ids,k[ids]]
        ids=ids[(actual<lo[ids])|(actual>hi[ids])]
        if not len(ids):
            return band,request,k+1
        request[ids]=rng.uniform(lo[ids],np.minimum(hi[ids],reach[ids]))
    raise ValueError('No in-band nearest point found')


def relabel(data,epoch):
    from .model import features
    if not hasattr(data,'ranges'):
        data.ranges=(data.states[:,1:,:3]-data.x[:,None,:3]).norm(dim=2).cpu().numpy()
    band,requested,tick=sample(data.ranges,epoch)
    data.k=torch.as_tensor(tick,device=data.x.device)
    data.goal=data.states[torch.arange(data.n,device=data.x.device),data.k,:3]
    data.f=features(data.x,data.goal,data.previous,data.condition)
    actual=data.ranges[np.arange(data.n),tick-1]
    assert (requested<=data.ranges.max(1)).all()
    return [dict(band_m=list(bounds),n=int(mask.sum()),distance_m=float(actual[mask].mean()),
                 k_min=int(tick[mask].min()),k_mean=float(tick[mask].mean()),k_max=int(tick[mask].max()))
            for i,bounds in enumerate(BANDS) if (mask:=band==i).any()]


def masked_target(target,k):
    mask=torch.arange(30,device=k.device)[None,:]<k[:,None]
    return target.masked_fill(~mask[:,:,None],0.)


def components(path,start,target,goal,boxes,commands,k):
    mask=torch.arange(30,device=k.device)[None,:]<k[:,None]
    e=coordinates(path,start)-target
    squared=(e*e.new_tensor([1.5,4.,1.,2.,3.,.5,2.5,2.])).square().sum(-1)
    state=(squared.masked_fill(~mask,0.).sum(1)/k).mean()
    dist=(path[:,:,:3]-goal[:,None]).norm(dim=-1)
    arrival=(dist.masked_fill(~mask,torch.inf).amin(1)-1).relu().square().mean()
    end=e[torch.arange(len(k),device=k.device),k-1]
    terminal=(end[:,[3,5,6,7]]*e.new_tensor([2.,1.,2.5,2.])).square().sum(1).mean()
    rel=path[:,:,None,:3]-start[:,None,None,:3]
    gap=((rel-50*boxes[:,None,:,:3]).abs()-50*boxes[:,None,:,3:6]).amax(-1)
    gap=gap.masked_fill(boxes[:,None,:,6]==0,torch.inf).amin(-1)
    clear=(3.5-gap).relu().square().masked_fill(~mask,0.).amax(1).mean()
    scales=commands.new_tensor([math.radians(10),math.radians(2)])
    changes=(commands[:,:,:2].diff(dim=1)/scales).square().sum(-1)
    smooth=(changes.masked_fill(~mask[:,1:],0.).sum(1)/(k-1).clamp_min(1)).mean()
    total=state+arrival+.2*terminal+.5*clear+.1*smooth
    return total,torch.stack((total,state,arrival,terminal,clear,smooth)).detach()
