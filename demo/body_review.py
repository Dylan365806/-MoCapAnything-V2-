"""Read-only motion diagnostics for the local Dog rig. Units are glTF model units."""
from pathlib import Path
import csv
import json
import re
import tempfile
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pygltflib import GLTF2

from foot_root import DEFAULT_FEET, accessor, available_runs, ranges
from multi_paw import fk, rig_tracks
from paw_review import frame_at, load_context

LABELS = ["头部", "肩部", "髋部"]
BLUE, GOLD, GREEN, RED = "#54adff", "#ffba59", "#43dac0", "#ff8279"
WHITE, MUTED = "#eff5fb", "#a4b8ce"
FONT = "C:/Windows/Fonts/msyh.ttc"
FONTS = {s: ImageFont.truetype(FONT, s) for s in (15, 17, 20, 24)}
# Body, head & neck, two forelimbs, two hindlimbs, tail. Visual proxy only.
WEIGHTS = [60, 12, 5, 5, 8, 8, 2]


def skeleton(path):
    g = GLTF2().load(str(path))
    local, offset, parent, names = rig_tracks(g)
    _, pos = fk(local, offset, parent)
    anim = g.animations[0]
    root = pos[:, 0].copy()
    for ch in anim.channels:
        if ch.target.path == "translation":
            if ch.target.node != g.skins[0].joints[0]:
                raise ValueError("当前诊断仅支持单根位移骨架。")
            root = accessor(g, g.binary_blob(), anim.samplers[ch.sampler].output).astype(float)
    pos += (root - pos[:, 0])[:, None]

    def joint(name):
        if "Bip01_" + name not in names:
            raise ValueError("此动作不符合 Dog 骨架。请选用 Dog 预测或其修正版本。")
        return pos[:, names.index("Bip01_" + name)]

    def pair(name):
        return (joint("L_" + name) + joint("R_" + name)) / 2

    shoulder, hip = pair("UpperArm"), pair("Thigh")
    trunk = (shoulder + hip) / 2
    parts = [trunk, (joint("Head") + joint("Neck")) / 2]
    for chain in [("UpperArm", "Forearm", "Hand"), ("Thigh", "Calf", "Foot")]:
        for side in ("L_", "R_"):
            a, b, c = [joint(side + name) for name in chain]
            parts.append((a + 2*b + c) / 4)
    parts.append(joint("Spine0_Tail2"))
    com = np.average(parts, axis=0, weights=WEIGHTS)
    return dict(root=root, trunk=trunk, com=com, shoulder=shoulder, hip=hip)


def support(mesh, n):
    if mesh.parent.name.startswith("root_"):
        package = mesh.with_name(mesh.name.removesuffix("_mesh.glb") + ".zip")
        with zipfile.ZipFile(package) as archive:
            lines = archive.read("contacts.txt").decode("utf-8").splitlines()
        mask = np.zeros((n, 4), bool)
        for j, name in enumerate(DEFAULT_FEET):
            row = next((line for line in lines if line.startswith(name + ":")), None)
            if row is None:
                return None
            for a, b in re.findall(r"(\d+)-(\d+)", row):
                mask[int(a)-1:int(b), j] = True
        return mask
    return None


def summary_ranges(mask):
    return "、".join(str(a+1) if b == a+1 else f"{a+1}–{b}" for a, b in ranges(mask)) or "无"


def diagnose(key, version):
    bvh = available_runs().get(key)
    if not bvh or not key.startswith("Dog ·"):
        raise ValueError("请选择 Dog 骨架动作。")
    directory = bvh.parents[4]
    original = bvh.with_name("Dog_mesh.glb")
    choices = [m for m in directory.glob("root_*/Dog*_mesh.glb")
               if m.with_name(m.name.removesuffix("_mesh.glb") + ".zip").is_file()]
    mesh = original
    if version != "原始预测":
        if not choices:
            raise ValueError("当前动作还没有 Root 结果。可选择原始预测，或先生成 Root。")
        mesh = max(choices, key=lambda p: p.parent.stat().st_mtime_ns)
    data = skeleton(mesh)
    raw = skeleton(original) if choices and mesh != original else data
    n = len(data["root"])
    if len(raw["root"]) != n or n < 2:
        raise ValueError("原始与修正动作帧数不匹配，或动作不足两帧。")
    mask = support(mesh, n)
    axis = (data["shoulder"] - data["hip"])[:, [0, 2]]
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-8)
    step = np.diff(data["root"][:, [0, 2]], axis=0)
    signed = np.r_[0., (step * axis[:-1]).sum(1)]
    length = np.median(np.linalg.norm(data["shoulder"] - data["hip"], axis=1))
    # Mark sustained backwards travel. The first marked frame ends a displacement.
    reverse = np.zeros(n, bool)
    for a, b in ranges(signed < 0):
        if b-a >= 3 and -signed[a:b].sum() > .04*length:
            reverse[a:b] = True
    try:
        ctx = load_context(key)
    except ValueError as exc:
        if "未找到" not in str(exc):
            raise
        ctx = dict(files=[], run=key)
    marks = {}
    anchors = directory / "body_landmarks.json"
    if anchors.is_file() and ctx["files"]:
        marks = json.loads(anchors.read_text(encoding="utf-8"))
    data.update(raw=raw["root"], raw_com=raw["com"], signed=signed, reverse=reverse,
                support=mask, ctx=ctx, marks=marks, tracks=None, quality=None,
                version=mesh.parent.name if mesh != original else "原始预测", key=key)
    return data


def track(data):
    ctx = data["ctx"]
    marks = data["marks"]
    if len(marks.get("1", {})) != 3:
        raise ValueError("请先在第 1 帧依次标记头、肩、髋。")
    n = len(data["root"])
    tracks = np.zeros((n, 3, 2), np.float32)
    quality = np.ones((n, 3))
    last = [0]*3
    prev = None
    for i in range(n):
        gray = cv2.cvtColor(frame_at(ctx, i+1), cv2.COLOR_BGR2GRAY)
        if i:
            pts = tracks[i-1].copy()
            params = dict(winSize=(33, 33), maxLevel=3)
            nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, **params)
            back, rev, _ = cv2.calcOpticalFlowPyrLK(gray, prev, nxt, None, **params)
            inside = ((nxt >= 0) & (nxt < gray.shape[::-1])).all(axis=1)
            valid = inside & ok.ravel().astype(bool) & rev.ravel().astype(bool)
            err = np.linalg.norm(back-pts, axis=1)
            valid &= np.isfinite(err) & (err < 5)
            tracks[i] = np.where(valid[:, None], nxt, pts)
            quality[i] = np.where(valid, np.exp(-err/3), 0)
        for name, xy in marks.get(str(i+1), {}).items():
            j = int(name)
            if i:
                # Distribute accumulated flow drift between consecutive user anchors.
                start = last[j]
                weights = np.linspace(0, 1, i-start+1)[:, None]
                tracks[start:i+1, j] += weights*(np.asarray(xy)-tracks[i, j])
            tracks[i, j] = xy
            quality[i, j] = 1
            last[j] = i
        prev = gray
    data.update(tracks=tracks, quality=quality)


def report(d):
    mask = d["support"]
    missing = summary_ranges(~mask.any(1)) if mask is not None else "无匹配的支撑记录"
    net = np.linalg.norm((d["root"][-1]-d["root"][0])[[0, 2]])
    lines = [f'{d["key"]}  /  {d["version"]}  ·  {len(d["root"])} 帧',
             f'水平净位移 {net:.4f} 模型单位，沿逐帧身体朝向累计 {d["signed"].sum():+.4f}。',
             "无踩稳标记帧（需核对接触）　" + missing,
             "持续反向帧（需结合表演判断）　" + summary_ranges(d["reverse"])]
    if d["tracks"] is not None:
        lines.append("光流低置信帧　" + summary_ranges((d["quality"] < .5).any(1)))
    elif not d["ctx"]["files"]:
        lines.append("缺少配对原片，仅显示骨架数据。")
    else:
        lines.append("请标记首帧头、肩、髋后追踪。")
    return "\n".join(lines)


def draw(d, frame):
    i = int(frame)-1
    n = len(d["root"])
    if not 0 <= i < n:
        raise ValueError("帧号越界，请重新加载动作。")
    im = Image.new("RGB", (1280, 720), "#0d1726")
    pen = ImageDraw.Draw(im)

    def label(x, y, s, color=WHITE, size=17):
        pen.text((x, y), s, font=FONTS[size], fill=color)

    def dot(x, y, color, r=5):
        pen.ellipse((x-r, y-r, x+r, y+r), fill=color, outline="#122031", width=2)

    label(24, 14, "质心与躯干  /  动作诊断", WHITE, 24)
    label(370, 21, d["version"], MUTED)
    label(1060, 16, f"第 {i+1:03} 帧  /  {n}", WHITE, 20)
    if d["ctx"]["files"]:
        src = frame_at(d["ctx"], i+1)
        image = Image.fromarray(cv2.cvtColor(src, cv2.COLOR_BGR2RGB))
        image.thumbnail((640, 360))
        im.paste(image, (24, 62))
        scale = image.width/src.shape[1]
        marks = d["marks"].get(str(i+1), {})
        if d["tracks"] is not None:
            marks = dict(enumerate(d["tracks"][i]))
            trail = d["tracks"][max(0, i-20):i+1, 1:].mean(axis=1)
            if len(trail) > 1:
                pen.line([tuple(p*scale+[24,62]) for p in trail], fill="#008783", width=3)
        for k, point in marks.items():
            j = int(k)
            x, y = np.array(point)*scale + [24, 62]
            color = RED if d["quality"] is not None and d["quality"][i,j]<.5 else GREEN
            dot(x, y, color, 6)
            pen.text((x+6,y-23), LABELS[j][0], fill="white",font=FONTS[15],stroke_width=2,stroke_fill="#163243")
    else:
        label(180,225,"缺少匹配原片 · 仅分析三维骨架",MUTED)
    label(24,432,"原片 · 头 / 肩 / 髋与肩髋中点轨迹",GREEN,15)
    label(690,60,"俯视轨迹   X / Z",WHITE,20)
    label(690,97,"根骨 Root",BLUE)
    label(812,97,"躯干",GREEN)
    label(898,97,"近似质心",GOLD)
    label(1034,97,"原始 Root",MUTED)
    series = [("raw",MUTED), ("root",BLUE), ("trunk",GREEN), ("com",GOLD)]
    all_pos = np.vstack([d[k][:,[0,2]] for k,_ in series])
    center = (all_pos.min(0)+all_pos.max(0))/2
    factor = min(510/max(.1,np.ptp(all_pos[:,0])),231/max(.1,np.ptp(all_pos[:,1])))
    for k,c in series:
        pts = (d[k][:,[0,2]]-center)*factor+[965,260]
        pen.line([tuple(p) for p in pts],fill="#2e4358",width=2)
        pen.line([tuple(p) for p in pts[:i+1]],fill=c,width=3)
        dot(*pts[i],c,6)
    mask = d["support"]
    if mask is not None:
        for j,name in enumerate(["左前","右前","左后","右后"]):
            label(692+j*90,400,name, GREEN if mask[i,j] else MUTED)
        if not mask[i].any():
            label(1060,400,"无踩稳标记",RED)
    else:
        label(695,400,"无支撑记录",MUTED)
    if d["reverse"][i]:
        label(690,430,"Root 持续反向 · 核对原片",RED)
    for row, title in enumerate(["沿身体朝向累计位移", "高度变化 · 相对首帧"]):
        y = 474+row*110
        label(24,y+4,title,WHITE,17)
        if row == 0:
            curves = [(d["signed"].cumsum(), BLUE)]
        else:
            curves = [(d[k][:,1]-d[k][0,1],c) for k,c in series[1:]]
        lo,hi = np.min([v for v,_ in curves]),np.max([v for v,_ in curves])
        x = np.linspace(245,1240,n)
        def pixel(v):
            return y+78-72*(v-lo)/max(hi-lo,.0001)
        pen.rectangle((245,y,1240,y+84),fill="#172638")
        for a,b in ranges(d["reverse"] if not row else (~mask.any(1) if mask is not None else np.zeros(n,bool))):
            pen.rectangle((x[a],y,x[b-1]+1,y+84), fill="#482f39")
        pen.line((245,pixel(0),1240,pixel(0)),fill="#455569")
        for v,c in curves:
            pen.line(list(zip(x,pixel(v))),fill=c,width=3)
            dot(x[i],pixel(v[i]),c)
        pen.line((x[i],y,x[i],y+84),fill=WHITE)
        label(24,y+30,"  ".join(f"{v[i]:+.3f}" for v,c in curves),MUTED,15)
        label(24,y+56,"红底 · 持续反向" if not row else "红底 · 无踩稳标记",RED,15)
    label(24,685,"模型单位  /  高度按 Root、躯干、近似质心排列  /  画面追踪使用像素，未换算为世界位移",MUTED,15)
    return np.asarray(im)


def write_csv(d, path):
    keys = ["raw","root","trunk","com","raw_com","shoulder","hip"]
    with open(path,"w",encoding="utf-8-sig",newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["帧","朝向位移增量","持续反向","踩稳左前","踩稳右前","踩稳左后","踩稳右后"]
                     + [k+"_"+axis for k in keys for axis in "XYZ"]
                     + [name+suffix for name in LABELS for suffix in ("_x像素","_y像素","_光流置信")])
        for i,v in enumerate(d["signed"]):
            mask = d["support"][i].astype(int).tolist() if d["support"] is not None else [""]*4
            video = [""]*9
            if d["tracks"] is not None:
                video = np.column_stack((d["tracks"][i],d["quality"][i])).ravel().tolist()
            out.writerow([i+1,v,int(d["reverse"][i]),*mask]+np.concatenate([d[k][i] for k in keys]).tolist()+video)



def setup_body_review(gr, run):
    with gr.Accordion("质心与躯干诊断 · Dog", open=False):
        gr.Markdown("选择上方动作后加载。蓝线为 Root，绿线为肩髋中点，橙线为分段加权的近似质心。"
                    "反向标记指连续至少 3 帧向后且累计超过肩髋距的 4%。红底提示复核，允许真实后退。")
        with gr.Row():
            version = gr.Radio(["最新 Root 修正", "原始预测"], value="最新 Root 修正", label="诊断来源")
            load = gr.Button("加载轨迹与原片", variant="primary")
        state = gr.State(None)
        frame = gr.Slider(1, 2, value=1, step=1, label="同步帧（从 1 开始）")
        picture = gr.Image(type="numpy", format="png", interactive=False, label="原片、俯视轨迹与曲线")
        notes = gr.Textbox(label="诊断记录", interactive=False)
        gr.Markdown("在左上原片依次点选首帧的头、肩、髋，再点击追踪。其他帧可选部位补点后重新追踪。"
                    "追踪结果是画面像素，跟拍或原地跑需另判。切换动作会清空本次标记。")
        with gr.Row():
            part = gr.Dropdown(LABELS, value=LABELS[0], label="补点部位")
            analyze = gr.Button("追踪躯干并更新曲线")
            export = gr.Button("导出逐帧 CSV")
        download = gr.File(label="诊断数据")
        gr.Markdown("近似质量占比取躯干 60%、头颈 12%、两前肢各 5%、两后肢各 8%、尾部 2%。"
                    "仅作动画参考。CSV 使用 glTF 坐标，Y 向上，raw 为原始 Root，com 为近似质心。")

        def reset():
            return None, gr.update(value=1,maximum=2), None, "", LABELS[0], None

        def start(key, mode):
            try:
                d = diagnose(key,mode)
                if d["marks"]:
                    track(d)
                return d,gr.update(value=1,maximum=len(d["root"])),draw(d,1),report(d),LABELS[0],None
            except (ValueError, OSError, KeyError, zipfile.BadZipFile) as exc:
                raise gr.Error(str(exc)) from exc

        def check(d,key,mode):
            if not d or d["key"] != key or (mode=="原始预测") != (d["version"]=="原始预测"):
                raise gr.Error("请加载当前动作。")

        def mark(d,key,mode,f,target,evt:gr.SelectData):
            check(d,key,mode)
            if not d["ctx"]["files"]:
                raise gr.Error("没有配对原片。")
            h,w = frame_at(d["ctx"], int(f)).shape[:2]
            scale = min(1,640/w,360/h)
            x,y = (np.array(evt.index)-[24,62])/scale
            if not (0<=x<w and 0<=y<h):
                raise gr.Error("请点击左上方原片中的身体部位。")
            idx = LABELS.index(target)
            d["marks"].setdefault(str(int(f)),{})[str(idx)] = [float(x),float(y)]
            d.update(tracks=None,quality=None)
            return d,draw(d,f),report(d)+"\n已补点，点击追踪更新。",LABELS[(idx+1)%3],None

        def compute(d,key,mode,f):
            check(d,key,mode)
            try:
                track(d)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            return d,draw(d,f),report(d),None

        def save(d,key,mode):
            check(d,key,mode)
            dest = Path(tempfile.mkdtemp(prefix="body_",dir=available_runs()[key].parents[4])) / "body_tracks.csv"
            write_csv(d,dest)
            return str(dest)

        outputs = [state,frame,picture,notes,part,download]
        for selector in [run,version]:
            selector.change(reset,outputs=outputs,queue=False)
        load.click(start,[run,version],outputs,api_name="body_diagnostics")
        frame.input(lambda d,f: draw(d,f) if d else None,[state,frame],picture,queue=False)
        picture.select(mark,[state,run,version,frame,part],[state,picture,notes,part,download],queue=False)
        analyze.click(compute,[state,run,version,frame],[state,picture,notes,download],api_name="track_trunk")
        export.click(save,[state,run,version],download,api_name="export_body_tracks")
