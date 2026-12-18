"""Simultaneous paw constraints and optional phase-matched repair for a periodic gait."""
import re
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from scipy.signal import find_peaks
from foot_root import ranges, solve, support_mask, sole_tracks, accessor
from pygltflib import GLTF2


def rig_tracks(g):
    skin = g.skins[0]
    nodes = skin.joints
    index = {node:j for j,node in enumerate(nodes)}
    parent = np.full(len(nodes), -1)
    for j,node in enumerate(nodes):
        for child in g.nodes[node].children or []:
            parent[index[child]] = j
    a = g.animations[0]
    count = g.accessors[a.samplers[0].input].count
    local = np.tile(np.eye(3),(count,len(nodes),1,1))
    for ch in a.channels:
        if ch.target.path=="rotation":
            q = accessor(g,g.binary_blob(),a.samplers[ch.sampler].output)
            local[:,index[ch.target.node]] = R.from_quat(q).as_matrix()
    offset = np.array([g.nodes[node].translation for node in nodes])
    return local,offset,parent,[g.nodes[node].name for node in nodes]


def fk(local, offset, parent):
    n,j = local.shape[:2]
    world = local.copy()
    positions = np.broadcast_to(offset,(n,j,3)).copy()
    for i,p in enumerate(parent):
        if p>=0:
            positions[:,i] = positions[:,p]+(world[:,p]@offset[i])
            world[:,i] = world[:,p]@local[:,i]
    return world, positions


def apply_animation(g, local, delta=None):
    blob = bytearray(g.binary_blob())
    for ch in g.animations[0].channels:
        idx = g.animations[0].samplers[ch.sampler].output
        data = accessor(g,blob,idx)
        if ch.target.path=="rotation":
            q = R.from_matrix(local[:,ch.target.node]).as_quat()
            signs = np.where(np.sum(q[1:]*q[:-1],axis=1)<0,-1.,1.)
            q[1:] *= np.cumprod(signs)[:,None]
            data[:] = q
            g.nodes[ch.target.node].rotation=data[0].tolist()
        elif ch.target.path=="translation" and delta is not None:
            data += delta
            g.nodes[ch.target.node].translation=data[0].tolist()
            g.accessors[idx].min=data.min(0).tolist()
            g.accessors[idx].max=data.max(0).tolist()
    g.set_binary_blob(bytes(blob))


def phase_repair(local,offset,parent,names,feet,points,setting):
    match=re.fullmatch(r"(左前|右前|左后|右后)\s*[,，]\s*(\d+)\s*-\s*(\d+)",setting.strip())
    if not match: raise ValueError("例如：右后,35-101（源帧，从 1 开始）")
    k=["左前","右前","左后","右后"].index(match[1])
    start,end=int(match[2])-1,int(match[3])
    if not 0<=start<end<=len(local) or end-start<16:
        raise ValueError("需选定包含至少两个重复步态周期的有效源帧区间。")
    donor=k^1
    world,pos=fk(local,offset,parent)
    # Compare stride in the local trunk frame so body yaw cannot change the lag.
    body=world[start:end,0].transpose(0,2,1)
    relative=points[start:end]-pos[start:end,:1]
    strides=np.einsum("fab,fkb->fka",body,relative)
    a=strides[:,donor,2]; b=strides[:,k,2]
    def corr(x,y):
        if min(np.std(x),np.std(y))<1e-6:return -1.
        return float(np.corrcoef(x,y)[0,1])
    lags=np.arange(2,len(a)//2+1)
    scores=np.array([corr(a[t:],a[:-t]) for t in lags])
    peaks=find_peaks(np.r_[-1,scores,-1])[0]-1
    candidates=[i for i in peaks if scores[i]>.72 and scores[i]>=scores.max()-.12 and lags[i]>=4]
    if not candidates: raise ValueError("区间内无法确认重复步频；请缩小到规则行走/跑步段，或留空。")
    period=int(lags[candidates[0]])
    t=np.arange(len(a))
    def phase_score(shift):
        valid=(t+shift>=0)&(t+shift<len(a))
        return corr(a[t[valid]+shift],b[valid])
    lag=max(range(-period//2,(period+1)//2),key=phase_score)
    if phase_score(lag)<.5:raise ValueError("两侧脚步的相位证据不足，未套用镜像。")
    sample=t+lag
    sample[sample<0]+=period
    sample[sample>=len(a)]-=period
    mirror=np.diag([-1.,1.,1.])
    weak=names.index(feet[k]); strong=names.index(feet[donor])
    chain=[]
    while weak>=0 and strong>=0 and weak!=strong:
        if not np.allclose(offset[weak],mirror@offset[strong],atol=.12*max(np.linalg.norm(offset[weak]),1e-4)):
            raise ValueError("左右骨架未沿本地 X 轴对称；请使用多足 IK 并关闭镜像步幅。")
        chain.append((weak,strong));weak=parent[weak];strong=parent[strong]
    blend=np.minimum(1,(t+1)/4)*.88
    if end<len(local): blend*=np.minimum(1,(len(t)-t)/4)
    for weak,strong in chain:
        orig=R.from_matrix(local[start:end,weak])
        target=R.from_matrix(mirror@local[start+sample,strong]@mirror)
        local[start:end,weak]=(orig*R.from_rotvec((orig.inv()*target).as_rotvec()*blend[:,None])).as_matrix()
    return f"{match[1]}肢体修正区间 {start+1}–{end}；周期 {period} 源帧，对侧采样偏移 {lag:+d} 帧。"


def detect(points,h,size):
    # Per-limb reference levels tolerate systematic height bias in a retargeted pose.
    baseline=np.percentile(h,18,axis=0)
    relative=h-baseline
    candidate=(relative < .105*size) & (h < np.percentile(h.min(1),20)+.15*size)
    candidate &= (h.min(1) < np.percentile(h.min(1),18)+.078*size)[:,None]
    speed=np.gradient(points[:,:,[0,2]],axis=0)
    votes=gaussian_filter1d((speed*candidate[:,:,None]).sum(1),3.,axis=0)
    length=np.linalg.norm(votes,axis=1)
    along=np.einsum('fki,fi->fk',speed,votes/np.maximum(length[:,None],1e-9))
    # Signed evidence excludes fast forward swing; low, slowly rolling feet may overlap.
    stride=gaussian_filter1d(np.maximum(along,0).max(1),2.)
    active=(length>.008*size)&(stride>.018*size)
    candidate[active]&=along[active]>-.13*stride[active,None]
    for j in range(4):
        for s,e in ranges(candidate[:,j]):
            if e-s<2:candidate[s:e,j]=False
    return candidate


def reachable_anchor(anchor, tracks, vertical, limit):
    """Move one stance target minimally to fit the full XYZ correction budget."""
    # A coordinate-wise constraint can still clip a diagonal reach on
    # the final frame of a plant. Seek a shared XZ target in the overlap
    # of the horizontal disks left after reserving the height correction.
    points = tracks[:,[0,2]]
    radius = np.sqrt(np.maximum(0., limit**2-vertical**2))
    candidate = anchor[[0,2]]
    for _ in range(12):
        offsets = candidate-points
        distances = np.linalg.norm(offsets,axis=1)
        worst = np.argmax(distances-radius)
        if distances[worst]-radius[worst] < 1.e-7:
            anchor[[0,2]] = candidate
            break
        candidate = points[worst]+offsets[worst]*(radius[worst]/distances[worst])
    return anchor


def limb_anchor(anchor, tracks, up, limit, limb, length):
    """Fit a common sole XZ that the whole leg can reach with the paw angle held."""
    p=tracks[:,[0,2]]
    q=p-limb[:,[0,2]]
    dy=limb[:,1]-up
    r=np.sqrt(np.maximum(0.,limit**2-up**2))
    # The anatomical reach and the correction budget must hold together.
    # Fall back to the previous target if no feasible improvement exists.
    centers=np.vstack((p,q))
    start=anchor[[0,2]]
    residual=np.sqrt(np.sum((q-start)**2,axis=1)+dy**2).max()-length
    if residual<=0:
        return anchor
    for relax in (0.,.25,.5,.75):
        radii=np.r_[r,np.sqrt(np.maximum(0.,(length+relax*residual)**2-dy**2))]
        if abs(dy).max()>length+relax*residual:continue
        candidate=start.copy()
        for _ in range(32):
            vec=candidate-centers
            dist=np.linalg.norm(vec,axis=1)
            k=np.argmax(dist-radii)
            if dist[k]-radii[k]<1.e-6:
                anchor[[0,2]]=candidate
                return anchor
            candidate=centers[k]+vec[k]*(radii[k]/dist[k])
    return anchor


def fit_legs(local,offset,parent,names,feet,points,h,root,mask,size,sliding=None,swing=None,fps=None):
    world,pos=fk(local,offset,parent)
    tracks=points+root[:,None]
    rapid = (swing is not None and len(root)>1 and
             np.percentile(np.linalg.norm(np.diff(root[:,[0,2]],axis=0),axis=1),80)*(fps or 15.)>1.95*size)
    for k,name in enumerate(feet):
        foot=names.index(name)
        # Two proximal joints for front arms, three for hind hocks where available.
        joints=[];node=parent[foot]
        for _ in range(2+(k>=2)):
            if node<0 or sum(parent==node)!=1:break
            joints.append(node);node=parent[node]
        if not joints:raise ValueError(f"{name} 缺少可独立求解的腿链。")
        correction=np.zeros_like(root); active=mask[:,k]
        limit=(.15 if swing is not None else .11)*size
        for s,e in ranges(active):
            anchor=np.median(tracks[s:e,k],axis=0)
            if swing is not None:
                # Keep both ends of a long plant inside the IK reach where possible.
                lo,hi=tracks[s:e,k].min(0),tracks[s:e,k].max(0)
                radius=np.maximum(.12*size,(hi-lo)*.5)
                anchor=np.clip(anchor,hi-radius,lo+radius)
                anchor=reachable_anchor(anchor,tracks[s:e,k],h[s:e,k]+root[s:e,1],limit)
                if rapid:
                    length=np.linalg.norm(offset[[foot,*joints[:-1]]],axis=1).sum()-.003*size
                    limb=pos[s:e,foot]-pos[s:e,joints[-1]]
                    anchor=limb_anchor(anchor,tracks[s:e,k],h[s:e,k]+root[s:e,1],limit,limb,length)
            correction[s:e]=anchor-tracks[s:e,k]
            correction[s:e,1]=-h[s:e,k]-root[s:e,1]
        if sliding is not None:
            glide=sliding[:,k]
            correction[glide,1]=-h[glide,k]-root[glide,1]
            active=active|glide
        if swing is not None:
            # A low swinging paw must not lift the entire rig off its stance feet.
            # Limit only its height, without pinning the forward swing in XZ.
            free = ~active
            clearance = .035*size*gaussian_filter1d(swing[:,k].astype(float),.8)
            lift = np.maximum(0.,clearance-h[:,k]-root[:,1])
            correction[free,1] = np.maximum(lift,gaussian_filter1d(lift,.7))[free]
            # Blend into/out of an anchor before applying joint limits. A glide
            # constrains height softly, never requiring the paw to snap down.
            pinned = mask[:,k]
            glide = sliding[:,k]
            correction[glide,1] = np.maximum(correction[glide,1],-.026*size)
            for a,b in ranges(~pinned):
                for i in range(a,b):
                    left = max(0,1-(i-a+1)/4) if a else 0
                    right = max(0,1-(b-i)/4) if b<len(root) else 0
                    smooth = (left*correction[max(a-1,0)]+right*correction[min(b,len(root)-1)])
                    correction[i] = (smooth+max(0,1-left-right)*correction[i])/max(1,left+right)
                    correction[i,1] = max(correction[i,1],clearance[i]-h[i,k]-root[i,1])
            active = active | (np.linalg.norm(correction,axis=1)>0)
        if not active.any():continue
        # Continue the boundary correction briefly into swing, tapering to zero.
        for s,e in (ranges(~active) if sliding is None else []):
            for i in range(s,e):
                left=(max(0,1-(i-s+1)/3) if s else 0)
                right=(max(0,1-(e-i)/3) if e<len(root) else 0)
                correction[i]=left*correction[max(0,s-1)]+right*correction[min(len(root)-1,e)]
        correction*=np.minimum(1,limit/np.maximum(np.linalg.norm(correction,axis=1),1e-9))[:,None]
        target=points[:,k]+correction
        sole_offset=np.einsum('fij,fj->fi',world[:,foot].transpose(0,2,1),points[:,k]-pos[:,foot])
        old_foot_rot=world[:,foot].copy()
        # Hold the paw's source orientation. The IK target is the ankle origin
        # implied by its desired sole position; only proximal joints may bend.
        ankle_goal=target-np.einsum('fij,fj->fi',old_foot_rot,sole_offset)
        if swing is not None:
            reference = local[:,joints].copy()
        for iteration in range(31 if rapid else 23 if swing is not None else 10):
            if iteration == 18:
                # Smooth the extra rotation only. Refit anchored XZ afterwards
                # so the filter cannot turn a plant into a sliding contact.
                relative = reference.transpose(0,1,3,2) @ local[:,joints]
                corrections = R.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(len(root),-1,3)
                smooth = gaussian_filter1d(corrections,.85,axis=0,mode="nearest")
                local[:,joints] = reference @ R.from_rotvec(smooth.reshape(-1,3)).as_matrix().reshape(reference.shape)
            wr,pp=fk(local,offset,parent)
            jac=np.concatenate([np.cross(wr[:,j].transpose(0,2,1),
                                 (pp[:,foot]-pp[:,j])[:,None,:]).transpose(0,2,1) for j in joints],axis=2)
            trans=jac.transpose(0,2,1)
            error=ankle_goal-pp[:,foot]
            if rapid and 18<=iteration<25:
                error *= mask[:,k,None]
            elif iteration >= 18:
                jac = jac[:,[0,2]]
                trans = jac.transpose(0,2,1)
                error = error[:,[0,2]]*mask[:,k,None]
            step=trans@np.linalg.solve(jac@trans+(size*.045)**2*np.eye(jac.shape[1]),error[:,:,None])
            for l,j in enumerate(joints):
                v=step[:,3*l:3*l+3,0]
                v*=np.minimum(1,.075/np.maximum(np.linalg.norm(v,axis=1),1e-8))[:,None]
                local[:,j]=local[:,j]@R.from_rotvec(.65*v).as_matrix()
        wr,_=fk(local,offset,parent)
        local[:,foot]=wr[:,parent[foot]].transpose(0,2,1)@old_foot_rot


def adjust(mesh,feet,manual,repair,states=None,root_hint=None,fps=None):
    g=GLTF2().load(str(mesh))
    local,offset,parent,names=rig_tracks(g)
    p,h,size=sole_tracks(g,feet)
    note=""
    if repair.strip():
        note=phase_repair(local,offset,parent,names,feet,p,repair)
        apply_animation(g,local)
        p,h,size=sole_tracks(g,feet)
    if len(p)<2:raise ValueError("需要至少两帧动作。")
    mask=support_mask(p,h,size,manual) if manual.strip() else detect(p,h,size)
    if states is not None:
        if states.shape!=mask.shape:raise ValueError("视频和动作帧数不符。")
        mask=states==2
    if root_hint is not None:
        if states is None or root_hint.shape!=(len(p),3) or not np.isfinite(root_hint).all():
            raise ValueError("视频求解结果与源动作不匹配。")
        root=root_hint.copy()
        segments=[(j,a,b) for j in range(4) for a,b in ranges(mask[:,j])]
    elif states is not None and not np.any(mask[1:] & mask[:-1]):
        root=np.zeros((len(p),3))
        segments=[]
    else:
        root,segments=solve(p,h,mask)
    if states is None and not manual.strip():
        root=gaussian_filter1d(root,1.2,axis=0,mode="nearest")
        root[:,[0,2]]-=root[:1,[0,2]]
    fit_legs(local,offset,parent,names,feet,p,h,root,mask,size,
             sliding=None if states is None else states==1,
             swing=states==0 if root_hint is not None else None,fps=fps)
    needed=np.maximum(0,-mesh_floor(g,local,offset,parent,root))
    root[:,1]+=np.maximum(needed,gaussian_filter1d(needed,.8))
    apply_animation(g,local,root)
    final,_,_=sole_tracks(g,feet)
    return local,root,segments,mask,final,note
def mesh_floor(g, local, offset, parent, root):
    """Evaluate the actual skinned surface, including toes outside the sole patch."""
    rot,pos=fk(local,offset,parent)
    pos+=root[:,None,:]
    blob=g.binary_blob()
    inv=accessor(g,blob,g.skins[0].inverseBindMatrices).reshape(-1,4,4).transpose(0,2,1)
    low=np.full(len(root),np.inf)
    for prim in g.meshes[0].primitives:
        att=prim.attributes
        v=accessor(g,blob,att.POSITION);j=accessor(g,blob,att.JOINTS_0)
        w=accessor(g,blob,att.WEIGHTS_0)
        relative=v[:,None,:]+inv[j,:3,3]
        for f in range(len(root)):
            y=np.einsum("vki,vki->vk",rot[f,j,1,:],relative)+pos[f,j,1]
            low[f]=min(low[f],(y*w).sum(1).min())
    return low

