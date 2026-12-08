import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

import gradio as gr
import numpy as np
from pygltflib import GLTF2

from foot_root import OUT, available_runs


REVIEWED = "所选动作的最近一次 Root / 逐爪修正"
ORIGINAL = "所选动作的原始预测"
UPLOAD = "上传已有的修正 ZIP"
BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")


def copy_mesh(package, folder):
    if not package:
        raise ValueError("请选择包含 *_mesh.glb 的动作 ZIP。")
    with zipfile.ZipFile(package) as pack:
        meshes = [i for i in pack.infolist() if i.filename.endswith("_mesh.glb")]
        if len(meshes) != 1 or meshes[0].file_size > 512 * 1024**2:
            raise ValueError("ZIP 需包含一个小于 512 MiB 的角色网格动画 *_mesh.glb。")
        mesh = folder / "Dog_mesh.glb"
        with pack.open(meshes[0]) as source, mesh.open("wb") as dest:
            shutil.copyfileobj(source, dest)
    return mesh


def motion_rate(mesh):
    # Some original exports use a different time base in BVH and GLB.
    model = GLTF2().load_binary(str(mesh))
    if any(item.uri for item in [*model.buffers, *model.images]):
        raise ValueError("请选择自包含的二进制 GLB。")
    if len(model.animations) != 1:
        raise ValueError("GLB 需要包含一个骨骼动作。")
    blob = model.binary_blob()
    tracks = sorted({s.input for s in model.animations[0].samplers})
    rate = None
    for index in tracks:
        a = model.accessors[index]
        if a.type != "SCALAR" or a.componentType != 5126 or a.count < 2:
            raise ValueError("GLB 中缺少有效的逐帧动画时间。")
        v = model.bufferViews[a.bufferView]
        times = np.ndarray((a.count,), dtype="<f4", buffer=blob,
                           offset=(a.byteOffset or 0) + (v.byteOffset or 0),
                           strides=(v.byteStride or 4,)).astype(float)
        step = (times[-1] - times[0]) / (a.count - 1)
        if not np.isfinite(step) or step <= 0 or not np.allclose(np.diff(times), step, atol=1e-5):
            raise ValueError("GLB 动画时间间隔不均匀。")
        current = 1 / step
        if not 1 <= current <= 240 or (rate is not None and abs(current-rate) > .001):
            raise ValueError("GLB 轨道帧率超出范围或不一致。")
        rate = current
    if rate is None:
        raise ValueError("GLB 没有动画轨道。")
    return rate


def bake(key, mode, package):
    if mode == UPLOAD:
        parent = OUT / "arp_imports"
    else:
        bvh = available_runs().get(key)
        if bvh is None:
            raise ValueError("请先选择已完成的动捕动作。")
        parent = bvh.parents[4]
        species = bvh.parent.name.split("#")[0]
        if mode == ORIGINAL:
            mesh = bvh.with_name(species + "_mesh.glb")
        elif mode == REVIEWED:
            choices = [m for m in parent.glob("root_*/*_mesh.glb")
                       if m.with_name(m.name.removesuffix("_mesh.glb") + ".zip").is_file()]
            if not choices:
                raise ValueError("这个动作还没有修正结果。请先生成 Root，或切换到原始预测。")
            mesh = max(choices, key=lambda m: m.parent.stat().st_mtime_ns)
        else:
            raise ValueError("请选择动作来源。")
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".arp_work_", dir=parent) as temp:
        stage = Path(temp)
        if mode == UPLOAD:
            mesh = copy_mesh(package, stage)
        fps = motion_rate(mesh)
        output = stage / "HB-CUSTOM-P8SU_ARP.blend"
        command = [str(BLENDER), "--background", "--python-exit-code", "1", "--python",
                   str(Path(__file__).with_name("retarget.py")), "--", str(mesh),
                   "--fps", str(fps), "--output", str(output)]
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        result = subprocess.run(command, env=env, capture_output=True, encoding="utf-8",
                                errors="replace", timeout=900, creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode or not output.is_file():
            log = result.stdout + "\n" + result.stderr
            logging.error("ARP failed: %s", log[-4000:])
            if "Source skeleton differs" in log or "Source bind pose differs" in log:
                raise ValueError("当前 HB 模板适配 Dog 源骨架。这份动作的骨架或绑定姿态不同。")
            raise ValueError("Blender 烘焙失败。请查看启动窗口中的 ARP 错误详情。")
        dest = Path(tempfile.mkdtemp(prefix="arp_", dir=parent)) / output.name
        output.replace(dest)
    origin = Path(package).name if mode == UPLOAD else f"{key} / {mesh.parent.name}"
    return str(dest), f"已生成 · {origin} · {fps:.3g} FPS"


def setup_arp():
    items = list(available_runs())
    run = gr.Dropdown(choices=items, value=items[0] if items else None, label="当前动作",
                      elem_id="arp-action", interactive=True, allow_custom_value=True)
    mode = gr.Radio([REVIEWED, ORIGINAL, UPLOAD], value=REVIEWED, label="动作来源")
    package = gr.File(label="修正动作 ZIP", file_types=[".zip"], type="filepath", visible=False)
    go = gr.Button("生成机器狗 Blender 工程", variant="primary")
    download = gr.File(label="下载机器狗工程（.blend）", interactive=False)
    status = gr.Markdown()

    def generate(key, source, upload):
        yield None, "正在用本机 Blender 烘焙…"
        try:
            yield bake(key, source, upload)
        except (ValueError, OSError, zipfile.BadZipFile, subprocess.TimeoutExpired) as exc:
            yield None, str(exc)

    mode.change(lambda value: (gr.update(visible=value == UPLOAD), None, ""),
                mode, [package, download, status], queue=False)
    for component in (run, package):
        component.change(lambda: (None, ""), outputs=[download, status], queue=False)
    go.click(generate, [run, mode, package], [download, status],
             api_name="export_arp_blend", concurrency_limit=1)
    return run
