"""Contact-based root translation for local MoCapAnything exports (glTF Y-up)."""
from pathlib import Path
import re
import json
import tempfile
import zipfile
import numpy as np
from pygltflib import GLTF2
from scipy.spatial.transform import Rotation
from scipy import sparse
from scipy.sparse.linalg import lsqr

OUT = Path(__file__).resolve().parents[1] / "demo_outputs" / "_app"
DEFAULT_FEET = ("Bip01_L_Hand", "Bip01_R_Hand", "Bip01_L_Foot", "Bip01_R_Foot")


def available_runs():
    items = {}
    for bvh in OUT.glob("*/out/**/*_rot6d_pred.bvh"):
        species = bvh.parent.name.split("#")[0]
        if bvh.with_name(species + "_mesh.glb").is_file():
            run = bvh.relative_to(OUT).parts[0]
            items[f"{species} · {run}"] = bvh
    return dict(sorted(items.items(), key=lambda item: item[1].stat().st_mtime, reverse=True))


def accessor(g, blob, i):
    a = g.accessors[i]
    v = g.bufferViews[a.bufferView]
    dims = {"MAT4": 16, "VEC4": 4, "VEC3": 3, "SCALAR": 1}
    dtype = {5121: "u1", 5123: "<u2", 5126: "<f4"}[a.componentType]
    if v.byteStride:
        raise ValueError("需要本项目导出的非交错 GLB。")
    return np.frombuffer(blob, dtype=dtype, count=a.count*dims[a.type],
                         offset=(v.byteOffset or 0)+(a.byteOffset or 0)).reshape(a.count, -1)


def sole_tracks(g, feet):
    blob = g.binary_blob()
    anim = g.animations[0]
    skin = g.skins[0]
    joints = list(skin.joints)
    names = [g.nodes[i].name for i in joints]
    if len(set(feet)) != 4 or any(name not in names for name in feet):
        raise ValueError("需指定四个不同的足部关节。当前骨架关节：" + ", ".join(names))
    by_node = {node: i for i, node in enumerate(joints)}
    count = len(accessor(g, blob, anim.samplers[0].input))
    local = np.tile(np.eye(4), (count, len(joints), 1, 1))
    for j, node in enumerate(joints):
        local[:, j, :3, 3] = g.nodes[node].translation
    for ch in anim.channels:
        j = by_node[ch.target.node]
        track = accessor(g, blob, anim.samplers[ch.sampler].output)
        if ch.target.path == "rotation":
            local[:, j, :3, :3] = Rotation.from_quat(track).as_matrix()
        elif ch.target.path == "translation":
            local[:, j, :3, 3] = track
    for j, node in enumerate(joints):  # project exports parents before children
        for child in g.nodes[node].children or []:
            local[:, by_node[child]] = local[:, j] @ local[:, by_node[child]]
    matrices = local @ accessor(g, blob, skin.inverseBindMatrices).reshape(-1,4,4).transpose(0,2,1)
    attr = g.meshes[0].primitives[0].attributes
    vertices = accessor(g, blob, attr.POSITION)
    bones = accessor(g, blob, attr.JOINTS_0)
    weights = accessor(g, blob, attr.WEIGHTS_0)
    dominant = bones[np.arange(len(bones)), weights.argmax(axis=1)]
    points, heights = [], []
    for name in feet:
        descendants = [joints[names.index(name)]]
        for node in descendants:
            descendants.extend(g.nodes[node].children or [])
        ids = np.flatnonzero(np.isin(dominant, [by_node[n] for n in descendants]))
        if not len(ids):
            raise ValueError(f"{name} 及其子骨没有蒙皮顶点，请选择上一级足骨。")
        ids = ids[vertices[ids,1] <= np.percentile(vertices[ids,1],12)]
        # Unwelded triangles may share a vertex. Bound memory for long clips.
        ids = ids[np.unique(vertices[ids], axis=0, return_index=True)[1]]
        if len(ids)>96:
            ids = ids[np.linspace(0,len(ids)-1,96,dtype=int)]
        v = np.column_stack((vertices[ids], np.ones(len(ids))))
        centers, lows = [], []
        for start in range(0,count,64):
            transforms = matrices[start:start+64, bones[ids], :3]
            xyz = np.einsum("fvkab,vb,vk->fva",transforms,v,weights[ids])
            centers.extend(np.median(xyz,axis=1))
            lows.extend(xyz[:,:,1].min(axis=1))
        points.append(centers)
        heights.append(lows)
    return np.stack(points,axis=1), np.stack(heights,axis=1), float(np.ptp(vertices[:,1]))


def ranges(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1),np.flatnonzero(edges == -1)))


def support_mask(points, h, stature, manual):
    n = len(h)
    if manual.strip():
        masks = np.zeros(h.shape, bool)
        rows = manual.strip().splitlines()
        if len(rows)!=4:
            raise ValueError("手工接触表需要四行，空支撑用 - 表示。")
        for j,row in enumerate(rows):
            if row.strip()=="-":
                continue
            for token in row.split(","):
                m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", token)
                if not m or not 1 <= int(m[1]) <= int(m[2]) <= n:
                    raise ValueError(f"无效区间 {token}。源动作共 {n} 帧，从 1 起算。")
                masks[int(m[1])-1:int(m[2]),j]=True
        return masks
    # Clip-relative support band rejects feet tucked together during flight.
    floor = np.percentile(h.min(axis=1), 18)
    masks = (h < floor + .085*stature) & (h < h.min(axis=1)[:,None] + .065*stature)
    # A low paw can also be swinging forward. Compare its planar velocity
    # with the direction of the backstroke inferred from low paws nearby.
    if n > 1:
        from scipy.ndimage import gaussian_filter1d
        speed = np.gradient(points[:, :, [0,2]], axis=0)
        vote = (speed*masks[:,:,None]).sum(axis=1)
        direction = gaussian_filter1d(vote,3.,axis=0)
        length = np.linalg.norm(direction,axis=1)
        direction /= np.maximum(length[:,None],1e-8)
        along = (speed*direction[:,None,:]).sum(axis=2)
        stride_speed = gaussian_filter1d(np.maximum(along,0).max(1),2.)
        # Keep a quiet foot in a stand or pivot; reject clear swing phases.
        moving = (length > .008*stature) & (stride_speed > .018*stature)
        masks[moving] &= along[moving] > .18*stride_speed[moving,None]
    for j in range(4):
        for start,end in ranges(masks[:,j]):
            if end-start<2:
                masks[start:end,j]=False
    return masks


def solve(points, h, mask):
    n = len(points)
    segments = [(j,s,e) for j in range(4) for s,e in ranges(mask[:,j])]
    if not any(e-s>=2 for j,s,e in segments):
        raise ValueError("没有跨帧的支撑段；请标记脚垫连续踩实的源帧区间。")
    # Each stance owns one unknown world anchor. Fit the root and all anchors
    # together; weak acceleration regularization carries velocity across flight.
    fr,seg,rhs = [],[],[]
    for k,(j,s,e) in enumerate(segments):
        fr.extend(range(s,e)); seg.extend([k]*(e-s)); rhs.extend(-points[s:e,j])
    m = len(fr)
    rows = np.arange(m)
    stance = sparse.coo_matrix((np.r_[np.ones(m),-np.ones(m)],
                                (np.r_[rows,rows],np.r_[fr,np.array(seg)+n])),
                               shape=(m,n+len(segments))).tocsr()
    accel = sparse.diags([1.,-2.,1.],[0,1,2],shape=(n-2,n)) if n>2 else sparse.csr_matrix((0,n))
    smooth = sparse.hstack([accel, sparse.csr_matrix((n-2,len(segments)))])
    origin = sparse.coo_matrix(([1.],([0],[0])),shape=(1,n+len(segments)))
    system = sparse.vstack([stance,.65*smooth,origin]).tocsr()
    target = np.vstack([rhs,np.zeros((n-1,3))])
    delta = np.zeros((n,3))
    for axis in (0,2):
        delta[:,axis] = lsqr(system,target[:,axis],atol=1e-10,btol=1e-10,iter_lim=10*(n+len(segments)))[0][:n]
        delta[:,axis] -= delta[0,axis]
    # Set the vertical coordinate using grounded samples. With no foot anchored,
    # interpolation leaves clearance when the legs tuck up.
    grounded = mask.any(axis=1)
    wanted = -np.where(mask,h,np.inf).min(axis=1)[grounded]
    vertical = sparse.vstack([sparse.eye(n,format="csr")[grounded], .8*accel]).tocsr()
    delta[:,1] = lsqr(vertical,np.r_[wanted,np.zeros(n-2)],atol=1e-10,btol=1e-10,iter_lim=10*n)[0]
    # No evidence for extrapolated travel before the first or after the last contact.
    first,last = np.flatnonzero(grounded)[[0,-1]]
    delta[:first]=delta[first]; delta[last+1:]=delta[last]
    delta[:,1] = np.maximum(delta[:,1],-h.min(axis=1))
    if not np.isfinite(delta).all():
        raise ValueError("根骨轨迹含无效坐标。")
    return delta,segments


def set_frame_times(g, count, fps):
    blob = bytearray(g.binary_blob())
    for idx in {sam.input for sam in g.animations[0].samplers}:
        times = accessor(g, blob, idx)
        if len(times) != count:
            raise ValueError("GLB 时间轨道与源帧数不符。")
        times[:, 0] = np.arange(count) / fps
        g.accessors[idx].min = [0.]
        g.accessors[idx].max = [float(times[-1, 0])]
    g.set_binary_blob(bytes(blob))


def move_glb(path, output, delta, fps=None):
    g = GLTF2().load(str(path)); blob = bytearray(g.binary_blob())
    anim = g.animations[0]
    ch = next(c for c in anim.channels if c.target.node==0 and c.target.path=="translation")
    idx = anim.samplers[ch.sampler].output
    track = accessor(g,blob,idx)
    track += delta
    g.nodes[0].translation=track[0].tolist()
    g.accessors[idx].min=track.min(0).tolist(); g.accessors[idx].max=track.max(0).tolist()
    g.set_binary_blob(bytes(blob))
    if fps is not None:
        set_frame_times(g, len(delta), fps)
    g.save_binary(str(output))


def export_root(bvh, output, feet_text="", manual="", multi=False, repair="", *, states=None, fps=None, root_hint=None, adjuster=None):
    species = bvh.parent.name.split("#")[0]
    mesh = bvh.with_name(species+"_mesh.glb")
    feet_text = feet_text or ""
    manual = manual or ""
    repair = repair or ""
    feet = [s.strip() for s in feet_text.split(",")] if feet_text.strip() else DEFAULT_FEET
    points,h,stature = sole_tracks(GLTF2().load(str(mesh)),feet)
    local = None
    note = ""
    if multi:
        from multi_paw import adjust, apply_animation
        local,delta,segments,mask,final,note = (adjuster or adjust)(mesh,feet,manual,repair,states=states,root_hint=root_hint,fps=fps)
    else:
        mask = support_mask(points,h,stature,manual)
        delta,segments = solve(points,h,mask)
        final = points+delta[:,None,:]
    source = bvh.read_text(encoding="utf-8")
    header,body = source.split("MOTION\n",1)
    if "CHANNELS 6 Xposition Yposition Zposition" not in header:
        raise ValueError("源 BVH 缺少预期的 Root 位移通道。")
    lines = body.strip().splitlines()
    if len(lines)-2!=len(delta):
        raise ValueError("BVH 与 GLB 帧数不同。")
    if multi:
        orders = re.findall(r"CHANNELS +[36] (.*)", header)
        if any(o.split()[-3:] != ["Zrotation","Yrotation","Xrotation"] for o in orders):
            raise ValueError("多足 IK 需要本项目导出的 ZYX 骨架。")
        eulers = Rotation.from_matrix(local.reshape(-1,3,3)).as_euler("ZYX",degrees=True).reshape(len(delta),-1)
    if fps is None:
        timing_path = next((folder / "paw_timing.json" for folder in bvh.parents
                            if folder.parent == OUT), None)
        if timing_path and timing_path.is_file():
            timing = json.loads(timing_path.read_text(encoding="utf-8"))
            if timing.get("frames") == len(delta) and 1 <= timing.get("fps", 0) <= 240:
                fps = timing["fps"]
    if fps is not None:
        lines[1]=f"Frame Time: {1/fps:.10f}"
    for i,line in enumerate(lines[2:]):
        x,y,z,angles=line.split(maxsplit=3)
        position=np.array([float(x),float(y),float(z)])+delta[i]
        if multi: angles = " ".join(f"{v:.6f}" for v in eulers[i])
        lines[i+2]=" ".join(f"{v:.8f}" for v in position)+" "+angles
    prefix = species+("_MultiPaw" if multi else "_RootMotion")
    bvh_out=output/(prefix+".bvh")
    bvh_out.write_text(header+"MOTION\n"+"\n".join(lines)+"\n",encoding="utf-8")
    mesh_out=output/(prefix+"_mesh.glb")
    skel_out=output/(prefix+"_skeleton.glb")
    for src,dst in [(mesh,mesh_out),(bvh.with_name(species+"_skeleton.glb"),skel_out)]:
        if multi:
            g=GLTF2().load(str(src))
            apply_animation(g,local,delta)
            if fps is not None:
                set_frame_times(g, len(delta), fps)
            g.save_binary(str(dst))
        else:
            move_glb(src,dst,delta,fps)
    contacts="\n".join(f"{feet[j]}: "+", ".join(f"{s+1}-{e}" for k,s,e in segments if k==j) for j in range(4))
    active=mask[1:] & mask[:-1]
    before=np.diff(points[:,:,[0,2]],axis=0)[active]
    after=np.diff(final[:,:,[0,2]],axis=0)[active]
    mean=lambda v: np.linalg.norm(v,axis=1).mean() if len(v) else 0.
    report=(f"{len(delta)} 帧，水平净位移 {np.linalg.norm(delta[-1,[0,2]]):.3f} 模型单位。"
            f"支撑段平均水平足滑 {mean(before):.5f} → {mean(after):.5f} 单位/帧。\n"+contacts)
    if multi:
        report += f"\n多足联合 IK；识别为至少双足支撑的帧数：{(mask.sum(1)>=2).sum()}。\n"+note
    zpath=output/(prefix+".zip")
    with zipfile.ZipFile(zpath,"w",zipfile.ZIP_DEFLATED) as pack:
        for p in (bvh_out,mesh_out,skel_out): pack.write(p,p.name)
        pack.writestr("contacts.txt",report)
    return str(mesh_out),str(zpath),report


def setup_ui(gr):
    from motion_library import import_package, experiment_links

    def history(key):
        bvh = available_runs().get(key)
        return experiment_links(bvh.parents[4] if bvh else None)

    def choices(key=None):
        items = list(available_runs())
        chosen = key if key in items else next(iter(items), None)
        return gr.update(choices=items, value=chosen), history(chosen)

    def upload(path):
        try:
            return choices(import_package(path, OUT))
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            raise gr.Error(str(exc)) from exc

    def process(run,feet,contacts,multi=False,repair=""):
        bvh=available_runs().get(run)
        if bvh is None: raise gr.Error("请先完成一次动捕，再刷新动作列表。")
        try:
            with tempfile.TemporaryDirectory(dir=bvh.parents[4]) as temp:
                mesh,archive,report=export_root(bvh,Path(temp),feet,contacts,multi,repair)
                # Keep only completed jobs, in unique directories for concurrent users.
                dest=Path(tempfile.mkdtemp(prefix="root_",dir=bvh.parents[4]))
                for p in Path(temp).iterdir(): p.replace(dest/p.name)
                return str(dest/Path(mesh).name),str(dest/Path(archive).name),report,history(run)
        except (ValueError,FileNotFoundError) as exc: raise gr.Error(str(exc)) from exc

    items = list(available_runs())
    with gr.Row():
        run = gr.Dropdown(choices=items, allow_custom_value=True, value=items[0] if items else None,
                          label="当前动作", scale=4, elem_id="root-action")
        refresh = gr.Button("刷新动作列表", scale=1)
    with gr.Accordion("导入原始动捕 ZIP", open=False):
        uploaded = gr.File(label="原始动作 ZIP", file_types=[".zip"], type="filepath")
    downloads = gr.HTML(value=history(items[0] if items else None))
    from source_motion import setup_source_review
    setup_source_review(gr, run, downloads, history)
    with gr.Accordion("足骨与支撑设置", open=False):
        feet=gr.Textbox(label="四个足骨（左前、右前、左后、右后），逗号分隔",value=", ".join(DEFAULT_FEET))
        contacts=gr.Textbox(label="支撑帧（可选）",lines=4,info="留空自动估计。手工按四足顺序每足一行，例如 1-12,28-39；无支撑填 -。帧号从源动作第 1 帧起算。")
        multi=gr.Checkbox(value=True,label="多足联合 IK（同时约束支撑脚，并调整腿部关节）")
        repair=gr.Textbox(label="弱腿修正（选填，双侧对称的周期步态）",info="指定腿和重复步态的源帧范围，如 右后,35-101。留空保留原始摆腿。")
    go=gr.Button("从支撑脚生成 Root", variant="primary")
    preview=gr.Model3D(label="Root 位移预览")
    download=gr.File(label="下载 BVH、GLB 和支撑区间")
    report=gr.Textbox(label="求解结果")
    refresh.click(lambda: choices(),outputs=[run,downloads],api_name="refresh_root_actions")
    uploaded.upload(upload,inputs=uploaded,outputs=[run,downloads],api_name="import_root_zip")
    run.input(history,inputs=run,outputs=downloads,api_name="get_experiment_downloads")
    def clear_result():
        return None,None,""
    run.change(clear_result,outputs=[preview,download,report],queue=False)
    go.click(process,inputs=[run,feet,contacts,multi,repair],outputs=[preview,download,report,downloads],api_name="solve_foot_root")
    from body_review import setup_body_review
    setup_body_review(gr, run)
    from paw_review import setup_review
    setup_review(gr,run,feet)
    return run,downloads,choices

