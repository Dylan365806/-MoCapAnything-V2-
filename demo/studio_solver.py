"""Reusable fixed-camera profile selection and full-surface optimization."""
from pathlib import Path
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d as blur
from scipy.spatial.transform import Rotation as R
from pygltflib import GLTF2
from foot_root import accessor,ranges,export_root,sole_tracks
from body_review import skeleton
from multi_paw import rig_tracks,fk
import multi_paw as mp
from studio_measure import measure
from studio_rise import detect as detect_rise,runs
smooth=blur
def aim(u,v):
    cross=np.cross(u,v)
    sine=np.linalg.norm(cross,axis=1)
    angle=np.arctan2(sine,(u*v).sum(1))
    return R.from_rotvec(cross*(angle/np.maximum(1e-12,sine))[:,None]).as_matrix()
def norm(v):
    return v/np.maximum(np.linalg.norm(v,axis=1),1e-8)[:,None]
def curve(loc,ofs,parents,names,translation):
    tail=[i for i,n in enumerate(names) if 'Spine0_Tail' in n]
    rot,pos=fk(loc,ofs,parents)
    pos+=translation[:,None,:]
    root=pos[:,tail[0],:].copy()
    # Guide the chain behind the pelvis; retain a smoothed lateral component.
    shoulder=.5*(pos[:,names.index('Bip01_L_UpperArm')]+pos[:,names.index('Bip01_R_UpperArm')])
    pelvis=pos[:,names.index('Bip01_Pelvis')]
    back=norm((pelvis-shoulder)[:,[0,2]])
    direction=norm(smooth((pos[:,tail[-1]]-root)[:,[0,2]],2,axis=0)+.25*back)
    yaw=norm(direction*.72+back*.28)
    before=rot[:,parents[tail[0]]]
    y=root[:,1].copy()
    for k,j in enumerate(tail):
        offset=ofs[tail[min(k+1,len(tail)-1)]]
        length=np.linalg.norm(offset)
        v0=rot[:,j]@offset
        low=[.083,.077,.072,.066,.060][k]
        dy=np.maximum(np.maximum(-.925*length,v0[:,1]),low-y)
        dy=np.clip(smooth(dy,1.25),-.925*length,.70*length)
        horizontal=norm(.7*yaw+.3*v0[:,[0,2]]/length)
        v=np.zeros_like(v0);v[:,1]=dy
        v[:,[0,2]]=horizontal*np.sqrt(np.maximum(0,length**2-dy**2))[:,None]
        new=aim(v0,v)@rot[:,j]
        loc[:,j]=before.transpose(0,2,1)@new
        before=new
        y+=dy
    return loc

def detect_walk(o,d,mask,images):
    fps=o['fps'];n=len(o['frames']);H=d['scale']*o['stature']
    if not all(f.get("subject") for f in o["frames"]):return dict(accepted=False,reason='missing mask')
    if (np.asarray(d["flight"])>0).any() or np.any(d['cyclic']):return dict(accepted=False,reason='possible flight or loop')
    cam=d['camera'];sec=lambda t:max(1,round(t*fps))
    if np.ptp(cam,axis=0).max()>.08*H:return dict(accepted=False,reason='moving camera')
    center=np.array([x['subject']['centroid'][0]for x in o['frames']])-cam[:,0]
    direction=np.sign(center[-1]-center[0])
    if abs(center[-1]-center[0])<1.1*H:return dict(accepted=False,reason="no sustained travel")
    tips=[np.array(f['subject']['tips'],float).reshape(-1,2)-c for f,c in zip(o['frames'],cam)]
    if any(not len(t) for t in tips):return dict(accepted=False,reason="missing ground")
    floor=np.percentile([t[:,1].max() for t in tips if len(t)],80)
    candidates=[t[(t[:,1]>=floor-.041*H)&(t[:,1]<=floor+.03*H),0] for t in tips]
    if any(floor-max(t[:,1])>.08*H for t in tips):return dict(accepted=False,reason="unconfirmed flight")
    tracks=[]
    for i,points in enumerate(candidates):
        available=set(range(len(tracks)))
        for x in points:
            live=[k for k in available if i-tracks[k][-1][0]<=sec(.07)]
            if live:
                k=min(live,key=lambda j:abs(np.median([p[1]for p in tracks[j]])-x))
                if abs(np.median([p[1]for p in tracks[k]])-x)<.062*H:
                    tracks[k].append((i,x));available.remove(k);continue
            tracks.append([(i,x)])
    # Sort each contact by front/back position during the planted phase.
    contacts=[[],[]]
    for t in tracks:
        if len(t)<sec(.22):continue
        a,b=t[0][0],t[-1][0]+1
        x=np.median([p[1]for p in t])
        rear=int(direction*(x-np.median(center[a:b]))<0)
        contacts[rear].append((a,b,x,t))
    if min(map(len,contacts))<2:return dict(accepted=False,reason='too few stationary intervals')
    torso=np.stack([d['final']['shoulder'][:,0],d['final']['hip'][:,0]],1)
    origin=np.median(d['torso'][:,:,0]-cam[:,None,0]-torso*d['scale'])
    proj=d['feet_world'][:,:,0]*d['scale']+origin
    state=np.full((n,4),-1,int);observed=np.full((n,4),np.nan)
    for k,chain in enumerate(contacts):
        # Only choose among the two alternating orders, using all contacts in a limb pair.
        def score(which):
            return sum(np.mean(abs(proj[a:b,2*k+(which+i)%2]-x)) for i,(a,b,x,t) in enumerate(chain))
        first=int(score(1)<score(0))

        for i,(a,b,x,t) in enumerate(chain):
            j=2*k+(first+i)%2

            state[a:b,j]=2
            for q,u in t:observed[q,j]=u
        for j in [2*k,2*k+1]:
            for a,b in runs(state[:,j]<0):
                if b-a>=sec(.11):
                    state[a:b,j]=0
    if np.mean((state==2).any(1))<.8:return dict(accepted=False,reason='sparse anchors')
    floor_gap=floor-np.array([t[:,1].max() if len(t) else np.nan for t in tips])
    # Near ground but still moving: possible stance without a horizontal lock.
    for t in np.flatnonzero(~(state==2).any(1)):
        if floor_gap[t]>.045*H or not len(candidates[t]):continue
        nearest=[]
        for j in range(4):
            for u in np.flatnonzero(np.isfinite(observed[:,j])&(abs(np.arange(n)-t)<=sec(.14))):
                distance=min(abs(candidates[t]-observed[u,j]))
                if distance<.14*H:nearest.append((distance+abs(u-t)*H*.012,j))
        if nearest:state[t,min(nearest)[1]]=1
        else:state[t,:]=-1
    return dict(accepted=True,states=state,seat=np.zeros(n,bool),floor=np.full(n,floor),observed=observed,gap=floor_gap)
def optimize(mesh,d,events,steps=520):
    import torch
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cpu':torch.set_num_threads(4)
    print(device)
    def T(x,dtype=torch.float32):return torch.as_tensor(x,dtype=dtype,device=device)
    def I(x):return T(x,torch.long)
    _,m,_,_=measure(mesh)
    g=GLTF2().load(str(mesh))
    loc,ofs,par,names=rig_tracks(g)
    body=d['final']; root=body['root'];n=len(root)

    clearance=np.minimum.reduce([m[q] for q in ['四爪','胸部','腹部','骨盆','后腿上部','前臂','头部']])
    root=root.copy()
    root[:,1]-=clearance
    old=loc.copy()
    if np.any(events['seat']):curve(loc,ofs,par,names,root-ofs[0])
    rotvec=R.from_matrix((old.transpose(0,1,3,2)@loc).reshape(-1,3,3)).as_rotvec().reshape(n,-1,3)
    tailw=blur(np.clip((clearance+.005)/.03,0,1),1.5)
    loc=old@R.from_rotvec((rotvec*tailw[:,None,None]).reshape(-1,3)).as_matrix().reshape(loc.shape)
    assert names[20]=='Bip01_Spine' and names[24]=='Bip01_Neck'
    t0=T(loc);origin=T(root);offset=T(ofs)
    active=[2,3,4,5,6,7,8,9,10,14,15,16,20,21,22,23,24,25,26,27,28,31,32,33,34,37,38,39]
    select=I(active)
    # Root is not necessarily identity. Build homogeneous transforms by binary lifting.
    levels=[];anc=par.copy()
    while (anc>=0).any():
        levels.append((I(np.maximum(anc,0)),T(anc>=0)[None,:,None,None].bool()))
        anc=np.where(anc>=0,anc[np.maximum(anc,0)],-1)
    v=T(np.zeros((n,len(active),3)));v.requires_grad_()
    trans=T(np.zeros((n,3)));trans.requires_grad_()
    def pose():
        u=v*.052
        x,y,z1=u.unbind(-1)
        zero=x*0
        A=torch.stack((zero,-z1,y,z1,zero,-x,-y,x,zero),-1).view(n,-1,3,3)
        # Cayley rotation, exact SO(3).
        delta=torch.eye(3,device=device)+(A+.5*(A@A))/(1+.25*(u*u).sum(-1,keepdim=True)[...,None])
        rot=torch.index_copy(t0,1,select,t0[:,select]@delta)
        pos=torch.cat(((origin+trans*.018)[:,None],offset[None,1:].expand(n,-1,-1)),1)
        h=torch.cat((rot,pos[...,None]),-1)
        for ix,ok in levels:
            p=h[:,ix]
            h=torch.where(ok,p[:,:,:,:3]@h+torch.nn.functional.pad(p[:,:,:,3:],(3,0)),h)
        return rot,h
    blob=g.binary_blob()
    inv=accessor(g,blob,g.skins[0].inverseBindMatrices).reshape(-1,4,4).transpose(0,2,1)
    a=g.meshes[0].primitives[0]
    xyz=accessor(g,blob,a.attributes.POSITION)
    bones=accessor(g,blob,a.attributes.JOINTS_0).astype(int)
    w=accessor(g,blob,a.attributes.WEIGHTS_0)
    dom=bones[np.arange(len(w)),w.argmax(1)]
    coeff=(np.einsum('vkij,vj->vki',inv[bones],np.c_[xyz,np.ones(len(xyz))])*w[:,:,None])
    # For a skinned vertex v, y[v] is linear in the concatenated world
    # Y rows of its bones. Accumulate all influence weights once.
    table=np.zeros((len(xyz),len(names),4),dtype=np.float32)
    np.add.at(table,(np.arange(len(xyz))[:,None],bones),coeff)
    groups=[[20,21],[22,23],[2],[8,14],[3,4,5,6,7],[27,33],list(range(34,37)),list(range(28,31)),list(range(16,20)),list(range(10,14)),[9,15],list(range(37,53)),[25,26,31,32]]
    rest=np.setdiff1d(np.unique(dom),np.concatenate(groups))
    if rest.size:groups.append(rest)
    partitions=[np.flatnonzero(np.isin(dom,gid)) for gid in groups]
    order=np.concatenate(partitions)
    assert len(np.unique(order))==len(xyz)==len(order)
    counts=[len(keys) for keys in partitions]
    assert min(counts)>0
    rows=T(table[order].reshape(len(order),-1))
    starts=I(np.cumsum([0]+counts[:-1]))
    def lows(h):
        y=h[:,:,1,:].reshape(n,-1)
        # Search all vertices, reuse the exact argmin for the derivative. Avoid
        # expanding all groups' gradients over the full surface on each step.
        with torch.no_grad():
            all_y=y@rows.T
            winner=starts+torch.stack([part.argmin(dim=1) for part in torch.split(all_y,counts,dim=1)],dim=1)
        return (y[:,None,:]*rows[winner]).sum(-1)
    from body_review import WEIGHTS
    mass=np.zeros(len(names))
    for ids,weights,total in zip([[26,32,8,14],[39,24],[32,33,34],[26,27,28],[14,15,16],[8,9,10],[5]],
                                [[1]*4,[1,1]]+[[1,2,1]]*4+[[1]],WEIGHTS):
        mass[ids]+=np.array(weights)*total/sum(weights)
    mass=T(mass/mass.sum())
    with torch.no_grad():
        _,ref=pose()
        assert np.max(abs((ref[:,:,1,3]@mass).cpu().numpy()-(body['com'][:,1]-clearance)))<.02
        assert np.max(abs(ref[:,:,:,3].cpu().numpy()-(fk(loc,ofs,par)[1]+root[:,None]-ofs[0])))<3e-6
        print('exact mesh',len(order),'points per pose')
    feet=I([34,28,16,10]);plane=I([0,2])
    state=events['states']
    pins=T(state==2)
    pair=pins[1:]*pins[:-1]
    anchor=d['feet_world'][:,:,[0,2]].copy()
    swing=np.zeros_like(state,float)
    for k in range(4):
        for a,b in ranges(state[:,k]==2):
            anchor[a:b,k]=np.median(anchor[a:b,k],axis=0)
        for a,b in ranges(state[:,k]==0):
            swing[a:b,k]=np.sin(np.linspace(0,np.pi,b-a+2)[1:-1])
    targets=T(anchor)
    lift=T(swing*.066)
    hide=T((state<0) if np.any(events['seat']) else (state==1))
    sit=T(blur(events['seat'].astype(float),1.65))
    footlocal=ref[:,feet,:,:3].transpose(-2,-1)@(T(d['feet_world']-clearance[:,None,None]*[0,1,0])-ref[:,feet,:,3])[...,None]
    gait=events['kind']=='walk'
    uv=d['torso']-d['camera'][:,None]
    delta_xy=T((uv-uv[:1])/[d['scale'],-d['scale']])
    visible=T((d['valid']&~d['duplicate'])[:,None,None])
    parts=I([26,32,8,14])
    def loss():
        _,h=pose()
        y=lows(h)
        diff=h-ref
        def sq(a):return (a*a).sum()
        stance=(h[:,feet,:,:3]@footlocal).squeeze(-1)+h[:,feet,:,3]
        err=sq(torch.relu(.0002-y)*1600)+sq((y[:,6:10]-.001)*pins*800)+sq((y[:,6:10]-.002)*hide*115)+sq(torch.relu(lift-y[:,6:10])*210)
        err+=sq(sit*(y[:,3]-.004)*230)
        err+=sq(diff[:,[24,26,32,39],:,3]*42)+sq(diff[:,39,:,:3]*5)
        err+=sq((stance[:,:,plane]-targets)*pins[:,:,None]*50)+sq(torch.diff(stance[:,:,plane],dim=0)*pair[:,:,None]*420)
        err+=sq(v*.38)+sq(trans*.4)+sq(torch.diff(v,dim=0)*1.7)+sq(torch.diff(v,n=2,dim=0)*2.3)+sq(torch.diff(trans,dim=0)*2)+sq(torch.diff(trans,n=2,dim=0)*3)+sq(torch.relu(torch.linalg.norm(v,dim=2)-6)*4)
        # Smooth acceleration of the actual pelvis and trunk, not only the update delta.
        err+=sq(torch.diff(h[:,[2,20,23],:,3],n=2,dim=0)*(120 if gait else 85))
        # Dampen isolated changes of vertical speed without flattening the rise.
        err+=sq(torch.diff(h[:,:,1,3]@mass,n=2,dim=0)*(480 if gait else 265))
        if gait:
            xy=h[:,parts,:2,3].reshape(n,2,2,2).mean(2)
            err+=sq((xy-xy[:1]-delta_xy)*visible*52)
        return err/n
    for it in [int(steps*.4),int(steps*.35),int(steps*.25)]:
        opt=torch.optim.LBFGS([v,trans],max_iter=it,history_size=20,line_search_fn='strong_wolfe')
        def closure():
            opt.zero_grad()
            e=loss();e.backward()
            return e
        print('loss',opt.step(closure).item(),loss().item())

    upd=pose()[0].detach().cpu().numpy()
    upd=R.from_matrix(upd.reshape(-1,3,3)).as_matrix().reshape(loc.shape)
    root2=root+trans.detach().cpu().numpy()*.018
    return upd,root2

def refine(bvh,ctx,obs,d,mesh,stage,options):
    n=len(d['states'])
    method=options['strategy']
    old=options.pop('previous',None)
    events=None
    kind=options.get('previous_kind') if method=='keep' else method
    safe=n<=320 and d['mode']=='固定机位' and not np.any(d['cyclic']) and not np.any(d['flight'])
    if safe and kind in ('auto','walk','rise'):
        if kind in ('auto','rise'):
            images=[];masks=[]
            for name in ctx['files']:
                im=cv2.imread(str(name),cv2.IMREAD_UNCHANGED)
                if im is None or im.ndim!=3 or im.shape[2]!=4:break
                if im.shape[1]>984:im=cv2.resize(im,(984,round(im.shape[0]*984/im.shape[1])),interpolation=cv2.INTER_AREA)
                images.append(im[:,:,:3]);masks.append(im[:,:,3])
            if len(images)==n:
                candidate=detect_rise(obs,d,masks,images)
                if candidate['accepted']:events=candidate;kind='rise'
        if events is None and kind in ('auto','walk'):
            candidate=detect_walk(obs,d,None,None)
            if candidate['accepted']:events=candidate;kind='walk'
    if events is None and method in ('walk','rise'):raise ValueError('原片不满足该模式的固定机位、轮廓或支撑要求，请改用自动或通用模式')
    if events is None:
        kind='base'
        events=dict(states=d['states'].copy(),seat=np.zeros(n,bool))
    options['kind']=kind
    events['kind']=kind
    states=events['states']
    if old is not None:states[:]=np.asarray(old)
    if options['ground']:
        # Reject tentative locks inconsistent with a user-defined floor. A point
        # on the line alone does not imply support; retain the velocity test.
        xy=d['xy'];w,h=obs['size'];(x1,y1),(x2,y2)=options['ground']
        level=(y1+(xy[:,:,0]/w-x1)*(y2-y1)/(x2-x1))*h
        gap=(level-xy[:,:,1])/(d['scale']*obs['stature'])
        visible=(d['score']>.23)&d['valid'][:,None]
        states[visible&(gap>.063)]=0
        states[visible&(gap<-.09)]=-1
        states[visible&(abs(gap)<.038)&(d['states']==2)]=2
    for j,a,b,s in options['manual']:
        states[a-options['first']:b-options['first']+1,j]=s
    changed=d['states']!=states
    d['states']=states
    d['phase'][changed]=np.array(['待核','摆动','滑动接触','支撑'])[states[changed]+1]
    d['reviewed']=bool(options['manual'] or options['ground'])
    if kind=='base':
        if not changed.any():return None
        from source_motion import global_root
        from foot_root import DEFAULT_FEET
        src=bvh.with_name('Dog_mesh.glb')
        p,y,size=sole_tracks(GLTF2().load(str(src)),DEFAULT_FEET)
        weight=d['solve_weight'].copy()
        weight[changed&(states==2)]=1.
        d['root_delta']=global_root(p,y,skeleton(src),d['torso'],d['scale'],d['forward'],d['camera'],d['cyclic'],d['stride'],states,weight,d['valid'],d['duplicate'],obs['fps'],d['centroid'],d['flight'],size,d['timing_active'])
        return export_root(bvh,stage,multi=True,states=states,fps=obs['fps'],root_hint=d['root_delta'])
    loc,absolute=optimize(mesh,d,events)
    src=bvh.with_name('Dog_mesh.glb')
    g=GLTF2().load(str(src));_,ofs,parents,_=rig_tracks(g)
    root=absolute-skeleton(src)['root']
    root[:,1]+=np.maximum(-mp.mesh_floor(g,loc,ofs,parents,root),0)
    mask=states==2
    def apply(path,feet,*args,**kw):
        gl=GLTF2().load(str(path));mp.apply_animation(gl,loc,root)
        points,_,_=sole_tracks(gl,feet)
        return loc,root,[(j,a,b)for j in range(4)for a,b in ranges(mask[:,j])],mask,points,'Sirius 全网格求解 · '+kind
    d['root_delta']=root
    return export_root(bvh,stage,multi=True,states=states,fps=obs['fps'],root_hint=root,adjuster=apply)
