"""Bake a reviewed Dog GLB onto the calibrated HB rig with local Auto-Rig Pro."""
import argparse
import math
from pathlib import Path
import sys

import bpy


def frame_rate(glb, override):
    if override:
        return override
    stem = glb.stem.removesuffix("_mesh").removesuffix("_skeleton")
    with glb.with_name(stem + ".bvh").open(encoding="utf-8-sig") as bvh:
        for line in bvh:
            if line.startswith("Frame Time:"):
                return 1 / float(line.split(":")[1])
    raise ValueError("Cannot determine frame rate. Supply --fps.")


def run(args):
    glb = args.glb.resolve(strict=True)
    output = (args.output or glb.with_name(glb.stem + "_HB_ARP.blend")).resolve()
    if output.exists() or output.suffix.lower() != ".blend":
        raise ValueError(f"Choose a new .blend output path: {output}")
    bpy.ops.wm.open_mainfile(filepath=str(args.template.resolve(strict=True)))
    scene = bpy.context.scene
    source = scene.objects[scene.source_rig]
    target = scene.objects[scene.target_rig]
    mapping = [b for b in scene.bones_map_v2 if b.name]
    roots = [b for b in mapping if b.set_as_root]
    if len(roots) != 1 or any(b.name not in target.pose.bones or b.source_bone not in source.pose.bones for b in mapping):
        raise ValueError("Template requires a valid mapped root and complete bone mapping")
    if target.get("arp_retarget_bound") or any(not t.mute for o in (source, target) for t in o.animation_data.nla_tracks):
        raise ValueError("Template must be unbound with no active NLA tracks")
    rate = frame_rate(glb, args.fps)
    scene.render.fps = round(rate)
    scene.render.fps_base = 1 if abs(rate - round(rate)) < 0.001 else round(rate) / rate
    before = set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    imported = set(scene.objects) - before
    arm, = [o for o in imported if o.type == "ARMATURE"]
    if set(arm.data.bones.keys()) != set(source.data.bones.keys()):
        raise ValueError("Source skeleton differs from this template")
    for bone in arm.data.bones:
        ref = source.data.bones[bone.name]
        if (bone.parent and bone.parent.name) != (ref.parent and ref.parent.name) or any(
            abs(x-y) > 1e-5 for r,s in zip(bone.matrix_local, ref.matrix_local) for x,y in zip(r,s)
        ):
            raise ValueError(f"Source bind pose differs at {bone.name}")
    action = arm.animation_data.action
    action.name = glb.stem + "_source"
    source.animation_data.action = action
    source.animation_data.action_slot = arm.animation_data.action_slot
    scene.source_action = action.name + "[%%%]" + arm.animation_data.action_slot.identifier
    for obj in imported:
        bpy.data.objects.remove(obj, do_unlink=True)
    first,last = map(round, action.frame_range)
    scene.frame_start,scene.frame_end = first,last
    scene.frame_set(first)
    bpy.context.view_layer.objects.active = target
    target.select_set(True)
    old = set(bpy.data.actions)
    result = bpy.ops.arp.retarget(frame_start=first, frame_end=last, interpolation_type="LINEAR")
    baked = target.animation_data.action
    if "FINISHED" not in result or not baked or baked in old or tuple(baked.frame_range) != (first,last):
        raise RuntimeError("ARP did not bake a new full-length action")
    baked.name = output.stem
    baked.use_fake_user = True
    root_name = roots[0].name
    def world_head(frame):
        scene.frame_set(frame)
        return target.matrix_world @ target.pose.bones[root_name].head
    start = world_head(first)
    end = world_head(last)
    if not all(math.isfinite(x) for x in (*start, *end)):
        raise ValueError("Invalid target root")
    scene.frame_set(first)
    for obj in [source, *source.children_recursive]:
        obj.hide_set(True)
        obj.hide_render = True
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            view = area.spaces.active.region_3d
            view.view_location = (start + end) * 0.5
            view.view_distance = max(view.view_distance, (end-start).length * 1.7)
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    print("ARP_BAKED", output, first, last, "root delta", tuple(end-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("glb", type=Path)
    parser.add_argument("--template", type=Path, default=Path(r"G:\机器狗智能体系\HB-CUSTOM-P8SU_Anim_0_ARP.blend"))
    parser.add_argument("--fps", type=float)
    parser.add_argument("--output", type=Path)
    run(parser.parse_args(sys.argv[sys.argv.index("--")+1:]))
