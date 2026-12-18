"""Fast lateral tracking. Independent exposures first, not repeated poses."""
import csv
from itertools import product

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d

from foot_root import ranges


def running_view(obs, torso, camera, valid, duplicate, scale, forward):
    seen=np.flatnonzero(valid & ~duplicate)
    if (obs.get("camera_info",{}).get("plane")!="地面" or not np.any(camera)
        or len(seen)<6 or np.median(abs(forward[seen,0]))<.85):
        return False
    guide=torso.mean(1)[:,0]-camera[:,0]
    vel=np.diff(guide[seen])*obs["fps"]/np.diff(seen)
    span=scale*obs["stature"]
    return bool(np.median(vel*forward[seen[1:],0])>1.8*span and
                np.median(abs(vel))>1.9*span)

def exposure_camera(obs, camera, valid, duplicate):
    """Interpolate motion per elapsed source frame for short road gaps."""
    if duplicate.sum()<.10*len(camera):
        return camera
    measured=np.asarray(obs["camera_info"]["measured"])
    seen=np.flatnonzero(valid & ~duplicate)
    a,b=seen[:-1],seen[1:]
    continuous=np.array([valid[i:j+1].all() for i,j in zip(a,b)],bool)
    reliable=measured[b] & (b-a<=3) & continuous
    if reliable.sum()<5 or np.all(reliable):
        return camera
    velocity=(camera[b,0]-camera[a,0])/(b-a)
    if np.median(abs(velocity[reliable]))<1.:
        return camera
    steps=np.diff(camera[:,0],prepend=0.)
    for k in np.flatnonzero(~measured[b] & (b-a<=3) & continuous):
        use=reliable & (abs(b-b[k])<=.4*obs["fps"])
        q=velocity[use]
        if len(q)>=3 and np.median(abs(q-np.median(q)))<.35*abs(np.median(q)):
            steps[b[k]]=np.median(q)*(b[k]-a[k])
    result=camera.copy()
    result[:,0]=steps.cumsum()
    return result

def temporal_paws(obs,torso,scale,p,body,duplicate,score):
    """Maintain identity through crossings with a small set of assignments.

    Each visible tip can explain only one foot. Unmatched observations are
    allowed. Use the predicted limb displacement as a soft transition cost.
    """
    predicted=torso.mean(1)[:,None]+(p-body["trunk"][:,None])[:,:,:2]*[scale,-scale]
    span=scale*obs["stature"]
    predicted[:,:,1]+=scale*(.055*obs["stature"]+.18*p[:,:,2])
    prev=None
    path=[]
    for i,row in enumerate(obs["frames"]):
        if duplicate[i]:continue
        tips=np.array((row["subject"] or {}).get("tips",[]),float).reshape(-1,2)
        dev=(tips[None]-predicted[i,:,None])/[span,.8*span]
        distance=np.linalg.norm(dev,axis=2)
        choices=[]
        for line in distance:
            best=np.argsort(line)[:3]
            choices.append([-1,*best[line[best]<.36]])
        comb=np.array([z for z in product(*choices) if len(set(z)-{-1})==4-z.count(-1)])
        ok=comb>=0
        tip=np.vstack([tips,np.zeros(2)])[comb]
        error=(tip-predicted[i])/span
        dist=np.linalg.norm(error/[1.,.8],axis=2)
        cost=np.where(ok,(dist/.20)**2,4.).sum(1)
        ind=np.argsort(cost)[:24]
        cost,ok,error,tip,dist=(v[ind] for v in (cost,ok,error,tip,dist))
        if prev is not None:
            common=ok[:,None]&last_ok[None]
            diff=np.linalg.norm((error[:,None]-last_error[None])/[.12,.11],axis=-1)
            transition=np.where(common,np.minimum(diff**2,3.5),.85*(ok[:,None]!=last_ok[None])).sum(2)
            values=prev[None]+transition*min(1.,(.036*obs["fps"])**2/(i-last))
            ptr=values.argmin(1)
            cost+=values.min(1)
        else:ptr=np.zeros(len(cost),int)
        path.append((i,ptr,ok,tip,dist))
        prev,last_ok,last_error,last=cost,ok,error,i
    if prev is None:
        return predicted, np.zeros_like(score)
    pointer=prev.argmin()
    result=predicted.copy()
    weights=np.zeros_like(score)
    for i,ptr,ok,tip,dist in reversed(path):
        accepted=ok[pointer] & (dist[pointer]<.325)
        result[i,accepted]=tip[pointer,accepted]
        weights[i,accepted]=np.exp(-.5*(dist[pointer,accepted]/.19)**2)
        pointer=ptr[pointer]
    for j in range(4):
        mask=weights[:,j]>.2
        if mask.any():
            for k in range(2):
                result[:,j,k]=np.interp(np.arange(len(result)),np.flatnonzero(mask),result[mask,j,k])
    for i in np.flatnonzero(duplicate & (np.arange(len(result))>0)):
        result[i]=result[i-1]
        weights[i]=weights[i-1]
    return result,weights

def timed_contact(obs,xy,score,torso,p,h,scale,camera,valid,duplicate,clearance,sweep,flight):
    """Require an interval of support in source, accounting for the phase edge."""
    seen=np.flatnonzero(valid&~duplicate)
    a,b=seen[:-1],seen[1:]
    size=obs["stature"]
    span=size*scale
    low=(h-h.min(1,keepdims=True)<.16*size)&(clearance<.04*size)
    can=low&(score>.25)&~sweep & (flight[:,None]==0)
    width=obs["size"][0]
    can&=(xy[:,:,0]>2)&(xy[:,:,0]<width-3)
    road=camera[b]-camera[a]
    center=torso.mean(1)
    stride=road[:,0]-center[b,0]+center[a,0]
    direction=np.sign(stride)[:,None]
    delta=xy[b]-xy[a]
    err=abs(delta-road[:,None,:])
    back=(p[b,:,0]-p[a,:,0])*direction
    rearward=(delta[:,:,0]-(center[b,0]-center[a,0])[:,None])*direction
    possible=(can[b]&can[a] & (abs(stride[:,None])>.025*span)&
               (err[:,:,1]<.055*span)&(rearward>.022*span)&(b-a<=max(3,round(obs["fps"]*.11)))[:,None])
    for k,(left,right) in enumerate(zip(a,b)):
        possible[k] &= valid[left:right+1].all() & can[left:right+1].all(0)
    # Some ground patches are at another depth. When both a front and
    # a rear paw travel together, retain an independent motion check.
    limit=.027*span+.22*abs(stride[:,None])
    strong=possible & (err[:,:,0]<limit) & (back>.005*size)
    shared=possible & (back>.01*size) & (err[:,:,0]<limit*1.65)
    together=np.abs(delta[:,:2,None,0]-delta[:,None,2:,0])<.045*span
    tandem=together&shared[:,:2,None]&shared[:,None,2:]
    strong|=np.hstack((tandem.any(2),tandem.any(1)))
    # Allow a contact boundary where the bone prediction is slightly
    # late, only if the adjacent interval has a confirmed backstroke.
    adj=np.zeros_like(strong)
    adj[:-1]|=strong[1:];adj[1:]|=strong[:-1]
    plant=strong | (possible & adj & (err[:,:,0]<limit) & (back>-.035*size))
    contact=np.zeros_like(low)
    for k,(left,right) in enumerate(zip(a,b)):
        contact[left:right+1]|=plant[k]
    # A frame mask is the union of accepted edges. Two adjoining plants
    # must not silently lock across a rejected forward step between them.
    # A single noisy ground-flow sample can still describe steady stance
    # when the paw retreats and the whole three-edge span agrees.
    holes=plant[:-2] & ~plant[1:-1] & plant[2:]
    for k,j in np.argwhere(holes):
        mid=k+1
        left,right=a[mid],b[mid]
        if right-left!=1:
            continue  # An unassigned intermediate frame already splits the lock.
        span_error=abs((delta[k:k+3,j,0]-road[k:k+3,0]).sum())
        span_limit=.027*span+.22*abs(stride[k:k+3].sum())
        if (possible[mid,j] and back[mid,j]>.005*size and
                np.all(direction[k:k+3]==direction[mid]) and span_error<span_limit):
            continue
        contact[left:right+1,j]=False
    for j in range(4):
        for left,right in ranges(contact[:,j]):
            if np.count_nonzero(~duplicate[left:right])<2:
                contact[left:right,j]=False
    return contact


def reachable_window(plant,obs,p,body,torso,scale,camera,score,duplicate,margin=.30):
    """Limit hard locks to a contiguous, reachable subset of visible contact."""
    guide=(torso.mean(1)[:,0]-camera[:,0])/scale-body["trunk"][:,0]
    guide=gaussian_filter1d(guide,.055*obs["fps"])
    positions=(p[:,:,0]+guide[:,None])/obs["stature"]
    selected=np.zeros_like(plant)
    for j in range(4):
        for a,b in ranges(plant[:,j]):
            idx=np.flatnonzero(~duplicate[a:b])+a
            if len(idx)<2:
                continue
            # A shared contact point can only absorb a bounded horizontal
            # drift. Keep uncertainty for rolling at touchdown or toe-off.
            if np.ptp(positions[idx[0]:idx[-1]+1,j])<=margin:
                selected[idx[0]:idx[-1]+1,j]=True
                continue
            best=-1
            pick=None
            confidence=np.cumsum(.5+score[idx,j])
            for k,left in enumerate(idx[:-1]):
                lo=hi=positions[left,j]
                for m in range(k+1,len(idx)):
                    right=idx[m]
                    seg=positions[idx[m-1]:right+1,j]
                    lo,hi=min(lo,seg.min()),max(hi,seg.max())
                    width=hi-lo
                    if width>margin and right>idx[k+1]:break
                    if width>max(margin,.34):break
                    value=confidence[m]-(confidence[k-1] if k else 0.)-width
                    if value>best:
                        best=value
                        pick=(left,right)
            if pick is not None:
                left,right=pick
                selected[left:right+1,j]=True
    return selected


def coupled_contact_motion(delta, com, paws, planted, score, guide_x, identity,
                           accel, stance_edges, forward, valid, duplicate, flight,
                           stature, fps):
    """Weak side-view push direction prior. No metric scale or load assumed."""
    dx = np.diff(delta[:,0])
    if (len(dx)<6 or np.percentile(abs(dx),80)*fps<=1.95*stature or
            np.median(abs(forward[:,0]))<.85 or len(stance_edges)<2):
        return
    x = delta[:,0]+com[:,0]
    moving = (dx*forward[:-1,0]*fps>stature) & (dx*np.diff(x)>0)
    safe = valid.copy()
    safe[1:] &= moving
    safe[:-1] &= moving
    if flight is not None:
        safe &= np.convolve(np.pad(flight>0,2),np.ones(5),"valid")==0
    # A repeated exposure can follow the solved curve, but is not another
    # image or another independent observation of a push.
    inner = safe[:-2] & safe[1:-1] & safe[2:]
    free = np.flatnonzero(inner)+1
    observed = ~duplicate[free]
    if observed.sum()<4:
        return
    feet = paws[:,:,0] + delta[:,0,None]
    anchor = feet.copy()
    for a,b,j in stance_edges:
        anchor[a:b+1,j] = np.median(feet[a:b+1,j])
    # Only the direction outside the planted footprint is informative.
    # Never invent a foot to explain a missing contact or a flight phase.
    active = planted & (score>.25) & (~duplicate[:,None])
    relative = x[:,None]-anchor
    nearest = np.where(active,abs(relative),np.inf).argmin(1)
    push = relative[np.arange(len(x)),nearest]
    spans = (active & (relative>0)).any(1) & (active & (relative<0)).any(1)
    push[spans | ~active.any(1)] = 0.
    push = np.clip(2*push/stature,-1.,1.) * np.max(score*active,axis=1)
    curvature = (accel @ x)[inner]
    target = np.percentile(abs(curvature),75)*push[free]
    # Constrain changes of stance displacements. Near the leg solver's
    # reach budget, retain the existing displacement much more strongly.
    a,b,j = np.asarray(stance_edges).T
    edges = (identity[b]-identity[a])[:,free]
    stretched = abs(feet[b,j]-feet[a,j])>.26*stature
    tight = edges[stretched]
    D = (identity[1:]-identity[:-1])[:,free]
    A = accel[inner][:,free]
    high = abs(curvature)>.55*abs(curvature).max()
    peaks = A[high]
    normal = (sparse.diags(.49 + observed.astype(float)) + .16*(D.T@D) +
              25*(A.T@A) + 4*(edges.T@edges) + 2.e4*(tight.T@tight) +
              50*(peaks.T@peaks))
    err = guide_x[free]-delta[free,0]
    rhs = observed*err + 25*A.T@(target-curvature) - 20*peaks.T@curvature[high]
    shift = sparse.linalg.spsolve(normal.tocsc(),rhs)
    if not np.isfinite(shift).all():
        return
    correction = np.zeros(len(x))
    correction[free] = shift
    ratio = np.diff(correction)/np.where(moving,dx,1.)
    gain = min(1.,.05*stature/max(abs(shift).max(),1.e-10),
               .5/max(-ratio.min(),1.e-10))
    # Keep the previous visual and kinematic fit on conflicting evidence.
    for _ in range(4):
        visual = (err-gain*shift)[observed]
        updated = curvature+gain*(A@shift)
        if (visual@visual <= err[observed]@err[observed] and
                updated@updated <= curvature@curvature and
                abs(updated).max() <= abs(curvature).max()*1.05):
            delta[:,0] += gain*correction
            return
        gain *= .5


def write_windows(path, d, obs, names):
    """Inclusive source-frame intervals. Keep clean evidence apart from user edits."""
    origin = obs.get("clip",{}).get("source_first",1)
    seen = d["valid"] & ~d["duplicate"]
    rows = []
    for j,name in enumerate(names):
        for a,b in ranges(d["contact_candidates"][:,j]):
            def intervals(mask):
                return "、".join(f"{origin+a+u}–{origin+a+v-1}" for u,v in ranges(mask[a:b]))
            before = np.flatnonzero(seen[:a])
            after = np.flatnonzero(seen[b:])
            rows.append([name,a+1,b,origin+a,origin+b-1,int(seen[a:b].sum()),
                         origin+int(before[-1]) if len(before) else "",
                         origin+b+int(after[0]) if len(after) else "",
                         intervals(d["auto_locks"][:,j]),intervals(d["states"][:,j]==2)])
    with path.open("w",encoding="utf-8-sig",newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["足","候选起帧","候选止帧","原记录起帧","原记录止帧","独立画面数",
                         "前一有效原记录帧","后一有效原记录帧","自动锁定原记录区间","最终锁定原记录区间"])
        writer.writerows(sorted(rows,key=lambda row:row[1]))
