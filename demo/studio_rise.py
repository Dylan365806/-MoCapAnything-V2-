"""Offline sit -> walk detector. Only V5 observations, silhouettes and unreviewed rig tracks.
All thresholds are expressed in model heights and seconds. Intervals are half open.
"""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d,median_filter
from scipy.optimize import linear_sum_assignment

def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)

def detect(obs,d,masks,images=None):
    fps=float(obs['fps'])
    frames=obs['frames'];n=len(frames)
    def sec(t):return max(1,round(fps*t))
    def filt(x,t):return gaussian_filter1d(x,t*fps,axis=0,mode='nearest')
    def first(x,duration):
        return next((int(a) for a,b in runs(x) if b-a>=sec(duration)),None)
    def skip(reason):return dict(accepted=False,reason=reason)
    if n<sec(.6) or len(masks)<n:return skip('insufficient frames')
    if any(not f.get('subject') for f in frames):return skip('incomplete subject')
    if np.any(d['cyclic']):return skip('cyclic input')
    scale=float(d['scale']);H=scale*float(obs['stature'])
    if H<35:return skip('subject too small')
    cam=np.asarray(d['camera'],float)
    cx=np.asarray([f['subject']['centroid'][0] for f in frames])-cam[:,0]
    k=sec(.25)
    progress=np.median(cx[-k:])-np.median(cx[:k])
    if abs(progress)<H*.65:return skip('no sustained travel')
    direction=np.sign(progress)
    if not np.all(np.isfinite(cam)) or np.ptp(cam,axis=0).max()>.08*H:return skip('moving camera')
    boxes=np.array([f['subject']['box'] for f in frames])
    if np.any(boxes[:,:2]<=0) or np.any(boxes[:,:2]+boxes[:,2:]>=obs['size']):return skip('cropped subject')
    bottoms=boxes[:,1]+boxes[:,3]-1-cam[:,1]
    floor=median_filter(bottoms,size=2*sec(.12)+1,mode='nearest')
    if np.ptp(floor)>.16*H:return skip('unstable ground')
    tips=[]
    for i,o in enumerate(frames):
        pts=np.array(o['subject']['tips'],float).reshape(-1,2)-cam[i]
        tips.append(pts[abs(pts[:,1]-floor[i])<.065*H])
    if sum(len(t)>1 for t in tips[:k])<.75*k:return skip('initial feet unclear')
    rear=float(np.median([direction*min(direction*t[:,0]) for t in tips[:k] if len(t)]))
    leading=float(np.median([direction*max(direction*t[:,0]) for t in tips[:k] if len(t)]))
    span=abs(leading-rear)
    if not .35*H<span<1.5*H:return skip('initial base too narrow or wide')
    # Measure empty space immediately under the seated rump in a fixed image strip.
    gap=np.zeros(n)
    for i in range(n):
        m=masks[i]
        fg=cv2.resize(m.astype('uint8'),tuple(obs['size']),interpolation=cv2.INTER_NEAREST)>0
        cols=np.rint(rear+direction*np.arange(.11*span,.41*span)+cam[i,0]).astype(int)
        ys=fg[:,cols]
        bottom=np.where(ys.any(0),len(ys)-1-ys[::-1].argmax(0),-1)
        gap[i]=np.mean(floor[i]+cam[i,1]-bottom>.065*H)
    if np.median(gap[:k])>.18:return skip('no broad seat contact')
    release=first(gap>.26,.10)
    if release is None or release<k:return skip('no clear seat release')
    velocity=np.gradient(filt(cx,.045))*fps*direction/H
    onset=first((velocity>.35)&(np.arange(n)>=release-sec(.38)),.10)
    walk=first((velocity>1.15)&(np.arange(n)>=release)&(gap>.52),.12)
    if onset is None or onset>release or walk is None or walk-release>sec(.55):return skip('no coherent rise')
    # Find persistent tip locations in a short centred window, ignoring duplicated exposures.
    win=sec(.075)
    anchors=[]
    dup=np.array([bool(f.get('duplicate')) for f in frames])
    for i,pts in enumerate(tips):
        good=[]
        for x,y in pts:
            matches=[]
            for j in range(max(0,i-win),min(n,i+win+1)):
                if not len(tips[j]) or (dup[j] and i!=j):continue
                dist=np.linalg.norm((tips[j]-[x,y])*[1,1.5],axis=1)
                if min(dist)<.058*H:matches.append(tips[j][dist.argmin()])
            if len(matches)>=max(2,min(sec(.086),1+np.count_nonzero(~dup[max(0,i-win):min(n,i+win+1)])//2)) and all(abs(x-u)>.10*H for u in good):
                good.append(x)
        anchors.append(np.array(good))
    # Estimate the common translation from the two extreme contacts at the beginning.
    foot=np.asarray(d['feet_world'])[:,:,0]*scale
    bias=np.median([rear-np.median(direction*np.min(direction*foot[:k],1)),
                    leading-np.median(direction*np.max(direction*foot[:k],1))])
    pred=foot+bias
    speed=abs(np.gradient(filt(pred,.024),axis=0))*fps/H
    locked=np.zeros((n,4),bool)
    observed=np.full((n,4),np.nan)
    resting=np.median(pred[:onset],axis=0)
    for i,x in enumerate(anchors):
        if len(x)==0:continue
        error=abs(pred[i,:,None]-x[None])/H
        cost=error+.060*speed[i,:,None]
        if i<onset:
            cost=.25*cost+.75*abs(resting[:,None]-x[None])/H
        if i:
            # Preserve an observed paw's identity through self-occlusion. Release it
            # as soon as its speed is high or the image anchor disappears.
            keep=(abs(observed[i-1,:,None]-x[None])<.085*H)&(speed[i,:,None]<2.45)
            cost-=.218*keep
        j,m=linear_sum_assignment(cost)
        for a,b in zip(j,m):
            if cost[a,b]<.44 and error[a,b]<.36 and speed[i,a]<3.1:
                locked[i,a]=True
                observed[i,a]=x[b]
    # A centred window can miss touchdown and toe-off by one exposure.
    # Only recover a boundary when the image still shows the SAME stationary tip.
    # Reject shared pixels: an occluded paw cannot inherit a visible paw's contact.
    restored=np.zeros_like(locked)
    for j in range(4):
        for a,b in runs(locked[:,j]):
            if b-a<sec(.10):continue
            for t,u in ((a-1,a),(b,b-1)):
                if t<0 or t>=n or not len(tips[t]) or not len(tips[u]):continue
                pt=tips[u][np.argmin(abs(tips[u][:,0]-observed[u,j]))]
                dist=np.linalg.norm(tips[t]-pt,axis=1)
                x,y=tips[t][dist.argmin()]
                if min(dist)>.021*H or abs(pred[t,j]-x)>.18*H:continue
                if np.any(abs(observed[t]-x)<.10*H):continue
                if t<a and (speed[t,j]>2.5 or abs(floor[t]-y)>.028*H):continue
                if t>=b and (speed[t,j]<2.45 or speed[t,j]>4.5):continue
                if t>=b and (t+1>=n or speed[t+1,j]<=speed[t,j]):continue
                locked[t,j]=True
                observed[t,j]=x
                restored[t,j]=True
    state=np.full((n,4),-1,int)
    trimmed=np.zeros((n,4),bool)
    for j in range(4):
        on=locked[:,j]
        for a,b in runs(~on):
            if a>0 and b<n and b-a<=sec(.075) and abs(observed[a-1,j]-observed[b,j])<.11*H and max(speed[a:b,j])<2.7:on[a:b]=True
        for a,b in runs(on):
            if b-a<sec(.10):on[a:b]=False
        # A tip can linger on a near-ground silhouette during push-off.
        # Check local texture flow and loss of foreground around the old footprint.
        if images is not None:
            shape=images[0].shape
            for a,b in runs(on):
                if b==n or b-a<=sec(.10):continue
                factor=shape[1]/obs['size'][0]
                h=H*factor
                x=round((np.nanmedian(observed[a:b,j])+cam[b-1,0])*factor)
                y=round((floor[b-1]+cam[b-1,1])*factor)
                R=round(.32*h);w=round(.065*h)
                if x<R or x+R>shape[1] or y<R or y+R>shape[0]:continue
                band=np.s_[R-round(.108*h):R+2,R-w:R+w]
                roi=np.s_[y-R:y+R,x-R:x+R]
                for i in range(max(a+sec(.10),b-sec(.10)),b):
                    if speed[i,j]<1.0:continue
                    before=masks[i][roi][band]>0
                    after=masks[i+1][roi][band]>0
                    if before.sum()<w or after.sum()>.78*before.sum():continue
                    pair=[cv2.cvtColor(images[t][roi],cv2.COLOR_BGR2GRAY) for t in (i,i+1)]
                    flow=cv2.calcOpticalFlowFarneback(*pair,None,.5,3,17,3,5,1.2,0)
                    motion=np.median(flow[band][before],axis=0)/factor-np.diff(cam[i:i+2],axis=0)[0]
                    # An incoming paw can hide the outgoing one. In a crossing,
                    # also look for an upward-moving patch losing most of its area.
                    nearby=abs(pred[i]-x/factor+cam[i,0])<.20*H
                    nearby[j]=False
                    crossing=np.any(nearby & (speed[i]>speed[i,j]))
                    fades=(before&after).sum()<.5*before.sum()
                    if np.linalg.norm(motion)*fps/H>.52 or (crossing and fades and motion[1]*fps/H<-.17):
                        on[i:b]=False
                        trimmed[i:b,j]=True
                        break
        # Repeated exposures have a single observation. Propagate the accepted
        # footprint unless the flow check explicitly vetoed it.
        for u,v in runs(dup):
            group=slice(max(0,u-1),v)
            on[group]=on[group].any() and not trimmed[group,j].any()
        state[on,j]=2
        # A hidden paw reappearing at the same location as a departing foot
        # must not be locked early. Leave low-velocity occlusion unclassified.
        for a,b in runs(~on):
            if a==0 and b>=release:continue
            if np.max(speed[a:b,j])>1.4 and b-a<=sec(.5) and (a>0 or b<n):
                state[a:b,j]=0
    if np.mean((state==2).any(1))<.85:return skip('low contact coverage')
    return dict(accepted=True,states=state,seat=np.arange(n)<onset,onset=onset,release=release,walk=walk,
                floor=floor,gap=gap,velocity=velocity,speed=speed,observed=observed,pred=pred,scale=H,trimmed=trimmed,restored=restored & (state==2))
