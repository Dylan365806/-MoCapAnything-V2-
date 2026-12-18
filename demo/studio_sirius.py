"""Blender entry point for a selected, immutable Sirius source version."""
import json,sys
from pathlib import Path
import bpy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sirius_retarget as sr

def solve(data,stand):
    d=data['result']
    states=np.array(d['states'])
    def xyz(x):return np.asarray(x)[:,:,[0,2,1]]*[1,-1,1] if np.ndim(x)==3 else np.asarray(x)[:,[0,2,1]]*[1,-1,1]
    body=d['final']
    shoulder=xyz(body['shoulder']);hip=xyz(body['hip'])
    mid=(shoulder+hip)/2
    axis=shoulder-hip
    span=np.linalg.norm(axis,axis=1)
    length=np.linalg.norm(stand['hip'][:2].mean(0)-stand['hip'][2:].mean(0))
    ratio=float(length/np.median(span))
    if not np.isfinite(ratio) or ratio<=0:raise ValueError('无效骨架比例')
    n=len(mid)
    yaw=sr.smooth(np.unwrap(np.arctan2(axis[:,1],axis[:,0])+np.pi/2),1.3)
    heading=np.array([sr.rot_z(a) for a in yaw])
    pitch=np.clip(np.arcsin(np.clip(axis[:,2]/span,-1,1)),-.64,.64)
    tilt=np.array([[[1,0,0],[0,np.cos(a),np.sin(a)],[0,-np.sin(a),np.cos(a)]] for a in pitch])
    rot=heading@tilt@stand['body_rot']
    pos=(mid-mid[:1])*ratio+stand['body_pos']
    # Fit height to the robot's stance instead of using frame one as a standing pose.
    pos[:,2]=stand['body_pos'][2]+(mid[:,2]-np.percentile(mid[:,2],78))*ratio
    pos[:,2]=np.clip(pos[:,2],stand['body_pos'][2]*.55,stand['body_pos'][2]*1.28)
    foot0=stand['foot']
    paws=xyz(d['feet_world'])
    local=np.einsum('fji,fkj->fki',heading,paws-mid[:,None])*ratio
    # Preserve individual fore-aft swing and keep lateral deviations within the machine's track.
    radius=np.median(np.abs(foot0[:,0]-stand['body_pos'][0]))
    local[:,:,0]=foot0[None,:,0]-stand['body_pos'][0]+np.clip(local[:,:,0]*.12,-radius*.22,radius*.22)
    local[:,:,1]=np.clip(local[:,:,1],-.96*length,.96*length)
    feet=pos[:,None]+np.einsum('fij,fkj->fki',heading,local)
    feet[:,:,2]=foot0[None,:,2]+np.clip(paws[:,:,2]*ratio,0,.29*length)
    for j in range(4):
        for a,b in np.flatnonzero(np.diff(np.r_[False,states[:,j]==2,False])).reshape(-1,2):
            feet[a:b,j,:2]=np.median(feet[a:b,j,:2],axis=0)
            feet[a:b,j,2]=foot0[j,2]
    return dict(pos=pos,rot=rot,foot=feet,ratio=ratio,heading=heading,length=length)

def fit_height(arm,scene,sol,errors):
    # Use the evaluated linkage at full extension. Keep all planted XY anchors.
    down=np.zeros((len(errors),2))
    for f in np.flatnonzero(errors.max(axis=1)>.0005):
        sr.refresh(scene,int(f)+1)
        for j in np.flatnonzero(errors[f]>.0005):
            hip=np.array(arm.pose.bones[f'leg{j}.thigh'].head)
            reached=np.array(arm.pose.bones[f'leg{j}.foot-clevis'].head)
            target=np.array(arm.pose.bones[sr.FOOT_HANDLES[j]].head)
            delta=hip-target
            radius=np.linalg.norm(hip-reached)
            if np.linalg.norm(delta)<radius+.0003 or delta[2]<=0:continue
            height=np.sqrt(max(0,(radius-.001)**2-delta[:2]@delta[:2]))
            down[f,j//2]=max(down[f,j//2],delta[2]-height)
    # Anticipate a reach limit over adjacent frames, without a one-frame dip.
    envelope=down.copy()
    for k in range(1,6):
        envelope[k:]=np.maximum(envelope[k:],down[:-k]-.003*k*k)
        envelope[:-k]=np.maximum(envelope[:-k],down[k:]-.003*k*k)
    correction=np.maximum(down,sr.smooth(envelope,1.1))
    # Pitch the trunk so that a long hind stride does not fully compress the front legs.
    tilt=np.clip((correction[:,1]-correction[:,0])*.75/sol['length'],-.20,.20)
    tilt=sr.smooth(tilt,1.1)
    adjust=np.array([[[1,0,0],[0,np.cos(a),np.sin(a)],[0,-np.sin(a),np.cos(a)]] for a in tilt])
    sol['rot']=sol['heading']@adjust@sol['heading'].transpose(0,2,1)@sol['rot']
    z=np.max(correction+tilt[:,None]*sol['length']*np.array([.5,-.5]),axis=1)
    return np.minimum(z,np.maximum(0,sol['pos'][:,2]-.145))

def main():
    src,out=map(Path,sys.argv[sys.argv.index('--')+1:])
    if out.exists():raise ValueError('目标已存在')
    meta=json.loads((src/'source_motion.json').read_text(encoding='utf8'))
    fps=float(meta['observations']['fps']);n=len(meta['result']['states'])
    scene=bpy.context.scene
    scene.render.fps=round(fps);scene.render.fps_base=round(fps)/fps
    arm=sr.find_rig()
    action=bpy.data.actions.get('站姿 · 标准站姿')
    if not action:raise ValueError('缺少标准站姿')
    stand=sr.read_stand(arm,scene,action)
    probe=sr.GroundProbe(arm,scene)
    sol=solve(meta,stand)
    _,ft=sr.bvh_positions(str(next(src.glob('*.bvh'))))
    feat=sr.dog_features(str(next(src.glob('*.bvh'))),(0,n),1/ft)
    lift=np.zeros(n)
    curves,clamp=sr.build_curves(arm,stand,feat,sol,lift)
    action,fc=sr.write_action(arm,'Sirius · '+src.name,curves,1)
    result=sr.evaluate(arm,scene,probe,sol,lift,1)
    before=float(result['gap'].max()*1000)
    correction=np.zeros(n)
    for _ in range(2):
        change=fit_height(arm,scene,sol,result['gap'])
        if change.max()<=0:break
        correction+=change
        sol['pos'][:,2]-=change
        curves,clamp=sr.build_curves(arm,stand,feat,sol,lift)
        sr.update_action(fc,curves,1,only=(sr.BODY,))
        result=sr.evaluate(arm,scene,probe,sol,lift,1)
    for _ in range(4):
        need=np.maximum(0,-result['lowest'])
        if need.max()<sr.GROUND_TOL/2:break
        shift=np.maximum(need,sr.smooth(need,1.2))
        lift+=shift
        sol['foot'][:,:,2]+=shift[:,None]
        curves,clamp=sr.build_curves(arm,stand,feat,sol,lift)
        sr.update_action(fc,curves,1,only=(sr.BODY,*sr.FOOT_HANDLES))
        result=sr.evaluate(arm,scene,probe,sol,lift,1)
    scene.frame_start=1;scene.frame_end=n;sr.refresh(scene,1)
    bpy.ops.wm.save_as_mainfile(filepath=str(out),copy=True)
    bpy.ops.wm.open_mainfile(filepath=str(out),load_ui=False,use_scripts=False)
    arm=sr.find_rig();scene=bpy.context.scene
    if scene.frame_end!=n or abs(scene.render.fps/scene.render.fps_base-fps)>.001:raise ValueError('时间轴回读不符')
    poses=[];bones=[sr.BODY,sr.NECK,sr.HEAD,sr.TAIL]+[f'leg{i}.thigh' for i in range(4)]+[f'leg{i}.foot-clevis' for i in range(4)]
    probe=sr.GroundProbe(arm,scene)
    result=sr.evaluate(arm,scene,probe,sol,lift,1)
    feet=[(k,v) for k,v,*_ in probe.bones if k in bones[8:12]]
    bones.extend(f'leg{i}.{part}' for part in ('shank','meta') for i in range(4))
    heights=[]
    for f in range(1,n+1):
        sr.refresh(scene,f)
        poses.append([list(arm.pose.bones[k].head) for k in bones])
        low={}
        for k,vertices in feet:
            row=np.array(arm.pose.bones[k].matrix)[2]
            low[k]=float(np.min(vertices@row[:3]+row[3]))
        heights.append([low.get(k,np.nan) for k in bones[8:12]])
    points=np.array(poses)
    mask=np.array(meta['result']['states'])==2
    slide=np.linalg.norm(np.diff(points[:,8:12,:2],axis=0),axis=2)[mask[:-1]&mask[1:]]
    stance=np.array(heights)[mask]
    report=dict(rig=arm.name,source=src.name,frames=n,fps=fps,scale=sol['ratio'],
        original_gap_mm=before,body_lowering_mm=float((correction-lift).max()*1000),
        stance_clearance_mm=float(max(0,stance.max())*1000) if stance.size and np.isfinite(stance).all() else None,
        gap_mm=float(result['gap'].max()*1000),penetration_mm=float(max(0,-result['lowest'].min())*1000),
        slip_mm=float(slide.mean()*1000) if slide.size else None,
        max_handle_clamp_deg=float(np.degrees(max(clamp.values(),default=0))),
        outside_frames=int((result['margin']<0).sum()),motion=np.round(points,5).tolist(),
        travel=np.round(points[-1,0]-points[0,0],5).tolist())
    (out.parent/'check.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding='utf8')
if __name__=='__main__':main()
