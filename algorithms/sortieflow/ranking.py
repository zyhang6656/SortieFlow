import numpy as np
shape=(13,2,7,5,5,4)

def indices(x,points,boxes):
    off=points[:,:2]-x[:2]
    distance=np.linalg.norm(off,axis=1)
    angle=(np.degrees(np.arctan2(off[:,1],off[:,0])-x[4])+180)%360-180
    # Bin signed waypoint bearing, bank and bank rate together with speed and distance.
    result=[np.clip(np.rint(angle/7.5)+6,0,12),distance>22.5,
            np.clip(np.rint(np.degrees(x[6])/15)+3,0,6),
            np.clip(np.rint(np.degrees(x[7])/20)+2,0,4),
            np.clip(np.rint((x[3]-15)/2)+2,0,4)]
    line=x[:3]+np.array([.25,.5,.75,1.])[None,:,None]*(points-x[:3])[:,None,:]
    gaps=np.maximum(abs(line[:,:,None,:]-boxes[:,:3])-boxes[:,3:],0)
    clearance=np.sqrt(np.min(np.sum(gaps*gaps,axis=-1),axis=(1,2)))
    result.append(np.searchsorted([2.,5.,10.],clearance))
    return np.stack(np.broadcast_arrays(*result),axis=1).astype(int)


def score(ix,counts,hits):
    # Hierarchical smoothing for bins with few observations.
    prior=hits.sum()/counts.sum()
    for dims in ((0,1),(0,1,2),(0,1,2,5),(0,1,2,3,5),tuple(range(6))):
        axes=tuple(i for i in range(6) if i not in dims)
        k=tuple(ix[:,i] for i in dims)
        prior=(hits.sum(axis=axes)[k]+20*prior)/(counts.sum(axis=axes)[k]+20)
    return prior

