"""Review source-frame paw observations before solving the exported skeleton."""
import json
import hashlib
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import median_filter, percentile_filter
from pygltflib import GLTF2
from foot_root import available_runs, sole_tracks, ranges, support_mask, export_root

PAWS = ["左前", "右前", "左后", "右后"]
CORNERS = ["地面远左", "地面远右", "地面近右", "地面近左"]
COLORS = [(20,185,255),(244,156,45),(42,194,86),(195,88,208)]

def frame_at(ctx, frame):
    frame=int(frame)
    if not 1<=frame<=len(ctx["files"]):raise ValueError("帧号越界")
    path=ctx["files"][frame-1]
    im=cv2.imread(path,cv2.IMREAD_REDUCED_COLOR_2)
    if im is None:raise ValueError("原片抽帧读取失败")
    width=min(960,im.shape[1])
    return cv2.resize(im,(width,round(im.shape[0]*width/im.shape[1])),interpolation=cv2.INTER_AREA)

def original_frames(bvh, runs, count):
    run_dir = bvh.parents[4]
    frames = sorted((run_dir / "frames" / bvh.parent.name).glob("*.png"))
    if frames or not run_dir.name.startswith("import_"):
        return frames, run_dir

    species = bvh.parent.name.split("#")[0]
    imported = run_dir / f"mocapanything_{species}.zip"
    if imported.is_file():
        with imported.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").digest()
        size = imported.stat().st_size
        for candidate in runs.values():
            folder = candidate.parents[4]
            if folder.name.startswith("import_") or candidate.parent.name.split("#")[0] != species:
                continue
            for package in folder.glob("mocapanything_*.zip"):
                if package.stat().st_size != size:
                    continue
                with package.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").digest() != digest:
                        continue
                frames = sorted((folder / "frames" / candidate.parent.name).glob("*.png"))
                if len(frames) == count:
                    return frames, folder
    return [], run_dir


def load_context(run):
    runs = available_runs()
    bvh = runs.get(run)
    if bvh is None:raise ValueError("请先选择已生成的动作")
    count = int(bvh.read_text(encoding="utf-8").split("Frames:")[-1].split()[0])
    files, source_dir = original_frames(bvh, runs, count)
    if not files:
        raise ValueError("未找到这个动作的原片抽帧。导入 ZIP 时会查找本机同一动作包的生成记录；若原任务已移除，请用原视频重新生成动作，再加载原片。")
    if len(files)!=count or count<3:raise ValueError("动作与原片抽帧未逐帧对应")
    ctx=dict(run=run,files=list(map(str,files)),marks={},grid=None)
    meta=source_dir/"paw_timing.json"
    if meta.is_file():
        timing=json.loads(meta.read_text(encoding="utf-8"))
        if timing["frames"]==count:ctx["fps"]=timing["fps"]
    return ctx

def initial_grid(img):
    # Infer a candidate ground band from the bottom edge of the main subject.
    h,w=img.shape[:2]
    edge=cv2.Canny(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),50,130)
    y,x=np.where(edge[:,w//6:5*w//6]>0)
    bottom=float(np.percentile(y,98)) if len(y) else .8*h
    far=np.clip(bottom-.16*h,.24*h,.8*h)
    # Use converging floor markings when both directions are observable.
    # A textureless studio floor supplies only a candidate band for manual calibration.
    near=.99*h
    guess=[[.27*w,far],[.73*w,far],[.96*w,near],[.04*w,near]]
    band=edge.copy();band[:int(far)]=0
    segments=cv2.HoughLinesP(band,1,np.pi/180,30,minLineLength=max(24,w//18),maxLineGap=7)
    sides=[[],[]]
    for x1,y1,x2,y2 in ([] if segments is None else segments.reshape(-1,4)):
        if abs(y2-y1)<max(12,.035*h):continue
        slope=(x2-x1)/(y2-y1)
        if not .14<abs(slope)<3.5:continue
        top=x1+slope*(far-y1);bottom_x=x1+slope*(near-y1)
        if -.25*w<bottom_x<1.25*w and 0<top<w:
            sides[int(slope>0)].append((top,bottom_x))
    if min(map(len,sides))>=2:
        left,right=[np.median(side,axis=0) for side in sides]
        if .12*w<right[0]-left[0]<right[1]-left[1] and left[1]<w/2<right[1]:
            return [[left[0],far],[right[0],far],[right[1],near],[left[1],near]]
    return guess

def transform(x,H):
    return cv2.perspectiveTransform(np.asarray(x,np.float32).reshape(-1,1,2),H).reshape(-1,2)

def ground_map(grid):
    q=np.float32(grid)
    if not cv2.isContourConvex(q.astype(np.int32)) or cv2.contourArea(q)<60:
        raise ValueError("地面四角必须围成凸四边形，请按远左、远右、近右、近左设置")
    return cv2.getPerspectiveTransform(q,np.float32([[0,0],[500,0],[500,220],[0,220]]))

def lk(a,b,points):
    points=np.float32(points).reshape(-1,2)
    dst,st,err=cv2.calcOpticalFlowPyrLK(a,b,points,None,winSize=(19,19),maxLevel=3)
    back,s2,_=cv2.calcOpticalFlowPyrLK(b,a,dst,None,winSize=(19,19),maxLevel=3)
    quality=st.ravel()*s2.ravel()*np.exp(-np.linalg.norm(back-points,axis=1)/2-err.ravel().clip(0,100)/45)
    return dst,np.nan_to_num(quality)

def camera_step(prev,gray,grid,points):
    mask=np.zeros_like(prev)
    cv2.fillConvexPoly(mask,np.int32(grid),255)
    x,y,w,h=cv2.boundingRect(np.int32(points))
    cv2.rectangle(mask,(x-24,0),(x+w+24,y+h+11),0,-1)
    features=cv2.goodFeaturesToTrack(prev,200,.012,8,mask=mask)
    if features is None or len(features)<10:return None
    src=features[:,0];dst,conf=lk(prev,gray,src);good=conf>.55
    if good.sum()<10:return None
    H,inliers=cv2.findHomography(src[good],dst[good],cv2.RANSAC,2)
    if H is None or inliers.sum()<9 or inliers.mean()<.65:return None
    support=src[good][inliers.ravel().astype(bool)]
    if np.ptp(support[:,0])<.22*gray.shape[1] or np.ptp(support[:,1])<.05*gray.shape[0]:return None
    if not np.isfinite(H).all() or np.linalg.cond(H)>1e7:return None
    return H

def analyze(ctx,feet,fps,moving):
    fps=float(fps)
    if not np.isfinite(fps) or not 1<=fps<=240:raise ValueError("请输入原片实际帧率 1–240")
    if len(ctx["marks"].get("1",{}))!=4:raise ValueError("请先在第 1 帧依次点选四只爪垫")
    bvh=available_runs()[ctx["run"]]
    model=GLTF2().load(str(bvh.with_name(bvh.parent.name.split("#")[0]+"_mesh.glb")))
    names=[s.strip() for s in feet.split(",")]
    _,heights,size=sole_tracks(model,names)
    rect=ground_map(ctx["grid"]); H=np.eye(3); camera_ok=True
    tracks=[]; stable=[]; scores=[]; transforms=[];prev=None
    for f in range(1,len(ctx["files"])+1):
        gray=cv2.cvtColor(frame_at(ctx,f),cv2.COLOR_BGR2GRAY)
        if prev is None:
            pts=np.zeros((4,2),np.float32); confidence=np.ones(4)
        else:
            new,c=lk(prev,gray,pts)
            if moving and camera_ok:
                step=camera_step(prev,gray,transform(ctx["grid"],H),pts)
                if step is None:camera_ok=False
                else:H=step@H
            confidence=np.minimum(c,.94*confidence+.06)
            pts=new
        for k,point in ctx["marks"].get(str(f),{}).items():
            pts[int(k)]=point;confidence[int(k)]=1
        distances=np.linalg.norm(pts[:,None]-pts[None,:],axis=2)
        ambiguous=((distances+np.eye(4)*1000).min(1)<5)
        inside=(pts[:,0]>=1)&(pts[:,0]<gray.shape[1]-1)&(pts[:,1]>=1)&(pts[:,1]<gray.shape[0]-1)
        tracks.append(pts.copy());scores.append(confidence.copy()*np.where(ambiguous,.3,1)*inside*camera_ok)
        stable.append(transform(pts,np.linalg.inv(H)));transforms.append(H.copy());prev=gray
    stable=np.array(stable);scores=np.array(scores); rectified=np.array([transform(p,rect) for p in stable])
    # Grid units are arbitrary. Use local projected paw-size tolerance, never metres.
    bodyspan=max(np.ptp(tracks[0][:,0]),.12*gray.shape[1])
    radius=max(2.,bodyspan*.022)
    window=max(3,round(fps*.13))
    y=stable[:,:,1]; ground_y=percentile_filter(y,88,size=(max(window*6,11),1),mode="nearest")
    raw_low=(heights-np.percentile(heights,10,axis=0))<size*.12
    close=(ground_y-y<radius*1.5)&(raw_low|(abs(y-np.percentile(y,90,axis=0))<radius))
    contact=close & (scores>.32)
    states=contact.astype(int)
    for k in range(4):
        # Compare the entire window with its first point to reject slow cumulative slide.
        quiet=np.zeros(len(y),bool)
        for f in range(window-1,len(y)):
            start=f-window+1
            if not np.all(contact[start:f+1,k] & (scores[start:f+1,k]>.58)):continue
            base=stable[start,k]
            refs=transform([base+[radius,0],base+[0,radius],base],rect)
            jac=(refs[:2]-refs[2]).T
            dif=rectified[start:f+1,k]-rectified[start,k]
            if np.max(np.linalg.norm(dif@np.linalg.pinv(jac).T,axis=1))<=1:
                quiet[start:f+1]=True
        states[quiet,k]=2
    return dict(tracks=np.array(tracks).tolist(),score=scores.tolist(),states=states.tolist(),
                transforms=np.array(transforms).tolist(),fps=fps,feet=feet,moving=moving)

def edit_rows(states):
    def fmt(mask):return ",".join(f"{a+1}-{b}" for a,b in ranges(mask)) or "-"
    return [[name,fmt(states[:,k]==2),fmt(states[:,k]==1)] for k,name in enumerate(PAWS)]

def edited(rows,n):
    if len(rows)!=4 or [r[0] for r in rows]!=PAWS:raise ValueError("请保持左前、右前、左后、右后的行顺序")
    sets=[support_mask(None,np.zeros((n,4)),1,"\n".join(str(r[i]).strip() or "-" for r in rows)) for i in (1,2)]
    if (sets[0]&sets[1]).any():raise ValueError("同一只爪的踩稳和滑动区间不能重叠")
    return 2*sets[0].astype(int)+sets[1]

def draw_frame(ctx,f,res=None,rows=None):
    f=int(f); img=frame_at(ctx,f)
    grid=np.float32(ctx["grid"])
    if res:grid=transform(grid,np.array(res["transforms"][f-1]))
    H=np.linalg.inv(ground_map(grid))
    for x in range(0,501,50):
        a,b=np.int32(transform([[x,0],[x,220]],H));cv2.line(img,a,b,(143,135,80),1)
    for y in range(0,221,22):
        a,b=np.int32(transform([[0,y],[500,y]],H));cv2.line(img,a,b,(143,135,80),1)
    pts=ctx["marks"].get(str(f),{})
    if res:pts=dict(enumerate(res["tracks"][f-1]))
    state=edited(rows,len(ctx["files"])) if rows else None
    for k,pt in pts.items():
        k=int(k);xy=tuple(np.int32(pt));label=["LF","RF","LH","RH"][k]
        if state is not None:
            label+=" "+(["REVIEW","SLIDE","LOCK"] if res["score"][f-1][k]<.58 else ["AIR","SLIDE","LOCK"])[state[f-1,k]]+f' {res["score"][f-1][k]:.2f}'
        cv2.circle(img,xy,5,COLORS[k],2,cv2.LINE_AA)
        origin=(xy[0]-28,xy[1]+([-22,16,-18,18][k]))
        cv2.putText(img,label,origin,0,.41,(20,20,20),3,cv2.LINE_AA)
        cv2.putText(img,label,origin,0,.41,COLORS[k],1,cv2.LINE_AA)
    return cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

def report(res):
    states=np.array(res["states"]);score=np.array(res["score"])
    lines=[]
    for k,name in enumerate(PAWS):
        segments=[f"{a+1}–{b} ({score[a:b,k].mean():.2f})" for a,b in ranges(states[:,k]==2)]
        weak=[f"{a+1}–{b}" for a,b in ranges(score[:,k]<.58)]
        lines.append(f"{name}  踩稳 "+(", ".join(segments) or "无")+"  ｜  待复核 "+(", ".join(weak) or "无"))
    return "\n".join(lines)

def save_result(ctx,res,rows,bvh,out):
    if res is None:raise ValueError("请先检测")
    states=edited(rows,len(ctx["files"]))
    mesh,archive,msg=export_root(bvh,out,res["feet"],multi=True,states=states,fps=res["fps"])
    payload=dict(version=1,run=ctx["run"],frame_base=1,grid=ctx["grid"],marks=ctx["marks"],
                 coordinate_system="pixels in resized source frame; glTF Y up, model units",
                 image_size=list(frame_at(ctx,1).shape[1::-1]),reviewed=rows,**res)
    doc=out/"paw_review.json";doc.write_text(json.dumps(payload,ensure_ascii=False),encoding="utf-8")
    with zipfile.ZipFile(archive,"a",zipfile.ZIP_DEFLATED) as z:z.write(doc,doc.name)
    return mesh,archive,msg

def setup_review(gr,run,feet):
    with gr.Accordion("视频逐爪检测与校正",open=False):
        gr.Markdown("加载已有动作，在第 1 帧按解剖左右点选四个爪垫。更换帧号可补点纠偏。地面网格优先拟合可见地面线，纹理不足时给出候选范围；请在第 1 帧校正四角。固定机位默认使用同一参照；移动机位缺少地面特征时请复核。")
        ctx=gr.State(None);result=gr.State(None)
        load=gr.Button("加载所选动作的原片")
        with gr.Row():
            frame=gr.Slider(1,2,value=1,step=1,label="源动作帧（从 1 开始）")
            target=gr.Dropdown(PAWS+CORNERS,value=PAWS[0],label="点选目标")
        picture=gr.Image(type="numpy",interactive=False,label="原片与地面网格 · 点击爪垫或地面角")
        with gr.Row():
            fps=gr.Number(value=30,label="原片帧率（旧任务请核实）")
            moving=gr.Checkbox(label="移动机位 · 用地面纹理补偿")
        detect=gr.Button("从原片检测四爪")
        notes=gr.Textbox(label="候选踩稳区间（平均置信度）与低置信度帧",interactive=False)
        table=gr.Dataframe(headers=["爪","踩稳区间","接地滑动区间"],datatype=["str"]*3,type="array",interactive=True,
                           label="可修改。用 1-12,28-39 表示闭区间；其余帧按腾空或待核处理")
        export=gr.Button("保存改判并生成多足 Root 与 IK")
        view=gr.Model3D(label="修正预览")
        download=gr.File(label="下载修正动画和逐爪记录")
        msg=gr.Textbox(label="处理结果")
        def startup(key):
            try:
                data = load_context(key)
                data["grid"] = initial_grid(frame_at(data, 1))
            except (ValueError, OSError) as exc:
                raise gr.Error(str(exc)) from exc
            return data,None,gr.update(maximum=len(data["files"]),value=1),draw_frame(data,1),[], "",None,None,"",PAWS[0],data.get("fps",30)
        outputs=[ctx,result,frame,picture,table,notes,view,download,msg,target,fps]
        load.click(startup,run,outputs,api_name="load_paw_video")
        run.change(lambda:(None,None,gr.update(value=1),None,[],"",None,None,"",PAWS[0],30),outputs=outputs,queue=False)
        def clickpoint(data,f,key,evt:gr.SelectData):
            if data is None:raise gr.Error("请先加载动作")
            f=int(f);xy=list(map(float,evt.index))
            if key in PAWS:
                idx=PAWS.index(key);data["marks"].setdefault(str(f),{})[str(idx)]=xy
                following=PAWS[(idx+1)%4]
            else:
                if f!=1:raise gr.Error("请回到第 1 帧校正地面")
                idx=CORNERS.index(key);q=np.array(data["grid"]);q[idx]=xy;ground_map(q)
                data["grid"]=q.tolist();following=CORNERS[(idx+1)%4]
            return data,None,draw_frame(data,f),following,[],"",None,None,""
        picture.select(clickpoint,[ctx,frame,target],[ctx,result,picture,target,table,notes,view,download,msg],queue=False)
        def preview(data,f,res,rows):
            return draw_frame(data,f,res,rows) if data else None
        frame.input(preview,[ctx,frame,result,table],picture,queue=False)
        table.input(preview,[ctx,frame,result,table],picture,queue=False)
        def compute(data,names,rate,cam,f):
            if data is None:raise gr.Error("请先加载动作")
            res=analyze(data,names,rate,cam);rows=edit_rows(np.array(res["states"]))
            return res,rows,report(res),draw_frame(data,f,res,rows),None,None,""
        detect.click(compute,[ctx,feet,fps,moving,frame],[result,table,notes,picture,view,download,msg],api_name="detect_paw_contacts")
        def apply(data,res,rows,key,names,rate,cam):
            if not data or not res or data["run"]!=key or names!=res["feet"] or rate!=res["fps"] or cam!=res["moving"]:
                raise gr.Error("动作或设置变动后请重新检测")
            bvh=available_runs()[key]
            with tempfile.TemporaryDirectory(dir=bvh.parents[4]) as temp:
                mesh,arc,summary=save_result(data,res,rows,bvh,Path(temp))
                dest=Path(tempfile.mkdtemp(prefix="root_video_",dir=bvh.parents[4]))
                for item in Path(temp).iterdir():item.replace(dest/item.name)
                return str(dest/Path(mesh).name),str(dest/Path(arc).name),summary
        export.click(apply,[ctx,result,table,run,feet,fps,moving],[view,download,msg],api_name="export_paw_review")


