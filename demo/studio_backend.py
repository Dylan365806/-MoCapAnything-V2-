"""Local Sirius workflow. Never accept filesystem locations from the browser."""
from pathlib import Path
import json, os, tempfile, uuid, shutil, subprocess, logging, threading, time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from foot_root import available_runs, OUT
from paw_review import load_context
from body_review import skeleton
from multi_paw import rig_tracks, fk
from pygltflib import GLTF2
from source_motion import MODES, observe, write_result
from arp_export import BLENDER
HERE=Path(__file__).resolve().parent
RIG=Path('G:/机器狗智能体系')
TEMPLATES={'sirius':'HB-XIAOTIAN2-ZVVY_R08.33_四腿渐进过渡.blend',
           'sirius-head':'HB-XIAOTIAN2-ZVVY_R08.33_头部旋转手柄跟随.blend',
           'arp':'HB-CUSTOM-P8SU_Anim_0_ARP.blend'}
def read(path):
    return json.loads(path.read_text(encoding='utf8')) if path.is_file() else {}
def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf8')
def runs():
    return {k:v for k,v in available_runs().items() if k.startswith('Dog · ')}
def resolve(key):
    bvh=runs().get(key)
    if bvh is None:raise ValueError('找不到该动作，请刷新动作列表')
    return bvh,bvh.parents[4]
def versions(parent):
    choices=[p for p in parent.glob('root_*') if (p/'source_motion.json').is_file() and next(p.glob('*_mesh.glb'),None)]
    return sorted(choices,key=lambda p:p.stat().st_mtime_ns)
def version(parent,vid):
    found=next((p for p in versions(parent) if p.name==vid),None)
    if not found:raise ValueError('所选版本不存在，请重新选择')
    return found
def timing(parent):
    return read(parent/'paw_timing.json')
def library():
    result=[]
    for key,b in runs().items():
        p=b.parents[4]
        t=timing(p)
        result.append(dict(key=key,title=t.get('source_run') or key,versions=len(versions(p))))
    return result
def info(key,vid):
    b,parent=resolve(key)
    t=timing(parent)
    choices=versions(parent)
    if not vid:vid=choices[-1].name if choices else 'raw'
    folder=version(parent,vid) if vid!='raw' else None
    mesh=next(folder.glob('*_mesh.glb')) if folder else b.with_name('Dog_mesh.glb')
    s=read(folder/'source_motion.json') if folder else {}
    d=s.get('result',{})
    body=skeleton(mesh)
    loc,ofs,par,names=rig_tracks(GLTF2().load(str(mesh)))
    _,pos=fk(loc,ofs,par)
    pos+=body['root'][:,None]-pos[:,:1].copy()
    n=len(pos)
    try:files=load_context(key)['files']
    except ValueError:files=[]
    rate=s.get('observations',{}).get('fps') or t.get('fps') or 30
    clip=s.get('observations',{}).get('clip') or t
    items=[dict(id='raw',title='原始骨架')]
    for i,p in enumerate(choices):
        label=time.strftime('%m/%d %H:%M',time.localtime(p.stat().st_mtime))
        items.append(dict(id=p.name,title=f'V{i+1} · {label}'))
    states=d.get('states') or [[-1]*4 for _ in range(n)]
    if len(states)!=n:raise ValueError('骨架帧数和标记不一致')
    return dict(key=key,vid=vid,versions=items,title=t.get('source_run') or key,
                fps=rate,count=n,first=int(clip.get('source_first',1)),frames=bool(files),parents=par.tolist(),
                poses=np.round(pos,5).tolist(),com=np.round(body['com'],5).tolist(),states=states,
                studio=s.get('studio') or {},mode=d.get('mode'),error=d.get('rmse'),slip=d.get('slip'),
                summary=s.get('summary',''),flight=d.get('flight'),metric=d.get('metric'),
                archive=bool(list(folder.glob('*.zip')) if folder else list(parent.glob('mocapanything_*.zip'))))
def validate(data,n,first):
    ground=data.get('ground')
    if ground is not None:
        q=np.array(ground,float)
        if q.shape!=(2,2) or not np.isfinite(q).all() or (q<0).any() or (q>1).any() or abs(q[0,0]-q[1,0])<.08:
            raise ValueError('在原片里点两个地面点，左右间距至少为画面宽度的 8%')
        if abs(np.diff(q[:,1])[0])>abs(np.diff(q[:,0])[0]):raise ValueError('地面线过陡，请重新标定')
        ground=q.tolist()
    edits=data.get('edits',[])
    if not isinstance(edits,list) or len(edits)>1000:raise ValueError('区间数量超出范围')
    for row in edits:
        if not isinstance(row,list) or len(row)!=4 or not all(type(z)==int for z in row):raise ValueError('无效的接触区间')
        j,a,b,state=row
        if j not in range(4) or not first<=a<=b<first+n or state not in [-1,0,1,2]:raise ValueError('脚爪或原片帧号超出当前动作')
    return ground,edits
def optimize(data,progress):
    key=data['key'];b,p=resolve(key);vid=data['vid']
    ctx=load_context(key)
    s=read(version(p,vid)/'source_motion.json') if vid!='raw' else {}
    progress('读取原片与骨架')
    obs=s.get('observations') or {}
    if not obs.get('frames'):obs=read(p/'studio_observations.json') or observe(ctx['files'],ctx.get('fps'))
    t=timing(p);first=int((obs.get('clip') or t).get('source_first',1))
    n=len(ctx['files'])
    if len(obs['frames'])!=n:raise ValueError('原片与骨架未对齐')
    ground,edits=validate(data,n,first)
    strategy=data.get('strategy','auto')
    if strategy not in ['auto','base','rise','walk','keep']:raise ValueError('无效优化方式')
    if strategy=='keep' and not s:raise ValueError('原始骨架尚无接触时段')
    mode=data.get('mode') or s.get('requested_mode') or MODES[0]
    if mode not in MODES[:-1]:raise ValueError('无效的机位模式')
    if ground and mode=='跟随机位':raise ValueError('两点地面线仅适用于固定机位')
    if ground:mode='固定机位'
    options=dict(ground=ground,edits=edits,first=first,parent=vid,strategy=strategy)
    if strategy=='keep':options['previous']=s['result']['states']
    options['previous_kind']=s.get('studio',{}).get('kind')
    options['manual']=s.get('studio',{}).get('manual',[]) if strategy=='keep' else []
    options['manual']=options['manual']+edits
    metric=s.get('result',{}).get('metric')
    calibration=(metric['first'],metric['last'],metric['meters']) if metric else None
    progress('分析支撑与位移，生成优化版本')
    path,_,_=write_result(b,ctx,obs,mode,calibration=calibration,studio=options)
    return dict(key=key,vid=path.name)
def generate(core,path,options,progress):
    cap=cv2.VideoCapture(str(path))
    fps=cap.get(5);n=int(cap.get(7));w,h=int(cap.get(3)),int(cap.get(4))
    a=int(options.get('first',1));b=int(options.get('last') or n)
    if not cap.isOpened() or not 1<=fps<=240 or not 1<=a<=b<=n or b-a<2:
        cap.release();raise ValueError(f'视频无法读取或帧区间有误，共 {n} 帧，至少选择 3 帧')
    try:
        if a!=1 or b!=n:
            progress('截取动作片段')
            path=path.with_name('clip.mp4')
            enc=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
            if not enc.isOpened():raise ValueError('无法写入截取视频')
            try:
                cap.set(1,a-1)
                for _ in range(a,b+1):
                    ok,im=cap.read()
                    if not ok:raise ValueError('截取视频时解码失败')
                    enc.write(im)
            finally:enc.release()
    finally:cap.release()
    progress('提取主体')
    sam=idx=None
    if options.get('sam',True):
        sam,_,_=core.segment_upload(str(path))
        if sam and sam.get('segs'):idx=0
    measured={}
    result=core.run(str(path),sam,idx,'zoo_side','Dog',progress=lambda f,desc='',**kw:progress(f'生成骨架 · {int(f*100)}%'),source_pass=measured)
    parent=Path(result[2]['value']).parent;key='Dog · '+parent.name
    files=list((parent/'frames').glob('*/*.png'))
    if len(files)==b-a+1:
        save(parent/'paw_timing.json',dict(fps=fps,frames=len(files),source_run=options['name'],source_first=a,source_last=b,native_fps=fps))
    if 'observations' in measured:save(parent/'studio_observations.json',measured['observations'])
    return dict(key=key,vid='raw')
def bake(data,progress):
    key=data['key'];b,p=resolve(key);vid=data['vid'];src=version(p,vid)
    template=data['template']
    if template not in TEMPLATES:raise ValueError('模板不存在')
    rig=RIG/TEMPLATES[template]
    if not rig.is_file():raise ValueError('模板不可用')
    s=read(src/'source_motion.json')
    if s['source']!=key:raise ValueError('动作来源不一致')
    fps=s['observations']['fps']
    progress('正在烘焙所选版本到目标骨架')
    dest=p/('studio_export_'+uuid.uuid4().hex[:12]);dest.mkdir()
    target=dest/'Sirius.blend'
    cmd=[str(BLENDER),'--background','--disable-autoexec','--python-exit-code','1']
    if template=='arp':
        cmd+=['--python',str(HERE/'retarget.py'),'--',str(next(src.glob('*_mesh.glb'))),'--fps',str(fps),'--output',str(target),'--template',str(rig)]
    else:
        cmd+=[str(rig),'--python',str(HERE/'studio_sirius.py'),'--',str(src),str(target)]
    proc=subprocess.run(cmd,capture_output=True,timeout=1200,encoding='utf8',errors='replace',creationflags=subprocess.CREATE_NO_WINDOW)
    (dest/'bake.log').write_text(proc.stdout+proc.stderr,encoding='utf8')
    if proc.returncode or not target.is_file():raise ValueError('重定向失败，保留优化版。'+(proc.stderr or proc.stdout)[-300:])
    doc=read(dest/'check.json')
    save(dest/'origin.json',dict(key=key,version=vid,template=rig.name,fps=fps))
    return dict(id=dest.name,vid=vid,key=key,report=doc,template=rig.name)
