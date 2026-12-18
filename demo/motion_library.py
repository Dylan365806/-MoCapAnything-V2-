"""Persistent experiment downloads and import of native MoCapAnything motion packages."""
from datetime import datetime
import hashlib
import html
from pathlib import Path
import re
import shutil
import tempfile
from urllib.parse import quote
import zipfile


def import_package(filename, out):
    if not filename:
        raise ValueError("请选择 MoCapAnything 导出的原始 ZIP。")
    path = Path(filename)
    # A content ID makes repeated or concurrent imports of the same package idempotent.
    with path.open("rb") as stream:
        key = "import_" + hashlib.file_digest(stream, "sha256").hexdigest()[:24]
    dest = out / key
    with zipfile.ZipFile(path) as pack:
        infos = pack.infolist()
        meshes = [info for info in infos if info.filename.endswith("_mesh.glb")]
        if len(meshes) != 1:
            raise ValueError("请上传含一个角色网格 GLB 的原始动捕 ZIP。")
        species = meshes[0].filename.removesuffix("_mesh.glb")
        if not re.fullmatch(r"[\w-]{1,100}", species):
            raise ValueError("角色名称与本项目的原始 ZIP 格式不匹配。")
        expected = [species+"_mesh.glb", species+"_skeleton.glb"]
        motions = [i.filename for i in infos if i.filename.endswith("_rot6d_pred.bvh")]
        if len(motions) != 1 or not re.fullmatch(r"[\w-]+_rot6d_pred\.bvh", motions[0]):
            raise ValueError("请上传动捕页面生成的原始包，需含 *_rot6d_pred.bvh。")
        required = expected + motions
        names = pack.namelist()
        if any(names.count(n)!=1 for n in required):
            raise ValueError("动作包中的骨架、网格或 BVH 缺失或重复。")
        if sum(pack.getinfo(n).file_size for n in required)>1024**3:
            raise ValueError("三个动作文件解压后超过 1 GiB。")
        if not dest.is_dir():
            incoming = out / ".incoming"
            incoming.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=incoming) as temp:
                stage = Path(temp) / "run"
                target = stage / "out" / "app" / "frames" / (species+"#import")
                target.mkdir(parents=True)
                for n in required:
                    with pack.open(n) as src,(target/n).open("wb") as dst:
                        shutil.copyfileobj(src,dst)
                    with (target/n).open("rb") as f:
                        prefix=f.read(32)
                    if not prefix.startswith(b"glTF" if n.endswith(".glb") else b"HIERARCHY"):
                        raise ValueError(f"动作文件格式无效：{n}")
                shutil.copyfile(path,stage/("mocapanything_"+species+".zip"))
                try:
                    stage.rename(dest)
                except OSError:
                    if not dest.is_dir(): raise
    return f"{species} · {key}"


def experiment_links(run_dir):
    if run_dir is None:
        return ""
    files=sorted(run_dir.glob("mocapanything_*.zip"))
    files+=sorted(run_dir.glob("root_*/*.zip"),key=lambda f:f.stat().st_mtime,reverse=True)
    links=[]
    for f in files:
        original=f.parent==run_dir
        label="下载原视频解析" if f.parent.name.startswith("root_source_") else "下载修复结果"
        title="下载原始动作 ZIP" if original else label+" · "+datetime.fromtimestamp(f.stat().st_mtime).strftime("%m-%d %H:%M:%S")
        identifier=run_dir.name if original else run_dir.name+"_"+f.parent.name
        filename=html.escape(f.stem+"_"+identifier+".zip",quote=True)
        url="/gradio_api/file="+quote(f.resolve().as_posix(),safe="/:")
        links.append(f'<a href="{url}" download="{filename}">{title}</a>')
    return "<br>".join(links)
