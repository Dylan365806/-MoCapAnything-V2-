"""Retarget a MoCapAnything quadruped BVH onto the Sirius (HB-XIAOTIAN2) control rig.

Run inside Blender. The source .blend is never saved; the result goes to --out.

    blender -b <sirius.blend> --python demo/sirius_retarget.py -- ^
        --bvh <clip.bvh> --out <copy.blend> --name "动捕 · 坐下"

Only three things are taken from the mocap: where each paw is relative to the
trunk, how the trunk tilts, and where neck / head / tail point. The BVH root
translation and the dog's joint angles are ignored. Planted feet keep their
handle on a fixed ground anchor, the body handle is fitted to those anchors, and
the rig's own linkage solves the legs. Every frame is then evaluated on the rig
and anything it cannot do (foot not reaching, part under the ground, centre of
mass outside the support area, joint limit hit) is listed in the report.
"""

import argparse
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

# --- Sirius rig names -------------------------------------------------------
BODY = "整机姿态"
FOOT_HANDLES = ["前三段腿.L", "前三段腿.R", "后三段腿.L", "后三段腿.R"]  # leg0..leg3
NECK, HEAD, TAIL = "颈", "头", "尾"
COM_BONE = "重心"
HELPER_COLLECTIONS = ("手柄", "重心", "工作空间")
LEG_LABEL = ["左前", "右前", "左后", "右后"]

# --- MoCapAnything dog skeleton ---------------------------------------------
# "Hand" / "Foot" are the wrist and the hock; the paw pads are Finger0 / Toe01.
# Leg roots are the joints that stay rigid on the trunk.
DOG_LEGS = [
    ("Bip01_L_Clavicle", "Bip01_L_Finger0"),
    ("Bip01_R_Clavicle", "Bip01_R_Finger0"),
    ("Bip01_L_Thigh", "Bip01_L_Toe01"),
    ("Bip01_R_Thigh", "Bip01_R_Toe01"),
]
DOG_NECK = ("Bip01_Neck", "Bip01_Head")
DOG_HEAD = ("Bip01_Head", "Bip01_Head_Muzzle")
DOG_TAIL = ("Bip01_Spine0_Tail", "Bip01_Spine0_Tail4")

# Working frame C: x forward, y left, z up.
# Dog BVH world is (X left, Y up, Z forward); the rig is (-Y forward, +X left, +Z up).
DOG2C = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
C2A = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

# --- solver settings (metres, on the robot's scale) --------------------------
SMOOTH_DOG = 1.5      # gaussian sigma in mocap frames, applied to joint positions
PAIR_SPLIT = 0.04     # front and hind imply body positions this far apart: one pair has stepped
PAIR_JOIN = 0.02      # they agree again: the stepping pair may land
T_BLEND = 6           # frames a foot takes to leave or regain its anchor
START_BLEND = 6       # frames used to leave the exact standing pose
REACH_TOL = 0.003     # foot further than this from its handle is "not reaching"
GROUND_TOL = 0.001    # part lower than this under the ground is "below ground"
NEAR_GROUND = 0.004   # part this close to the ground counts as resting on it


# ============================================================================
# small math helpers
# ============================================================================
def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def orthonormalize(m):
    u, _, vt = np.linalg.svd(m)
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    return u @ d @ vt


def smooth(x, sigma):
    """Gaussian smoothing along axis 0 with edge padding."""
    if sigma <= 0 or len(x) < 3:
        return np.array(x, dtype=float)
    r = max(1, int(math.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    x = np.asarray(x, dtype=float)
    pad = [(r, r)] + [(0, 0)] * (x.ndim - 1)
    xp = np.pad(x, pad, mode="edge")
    out = np.zeros_like(x)
    for j, kv in enumerate(k):
        out += kv * xp[j:j + len(x)]
    return out


def smooth_rot(r, sigma):
    return np.array([orthonormalize(m) for m in smooth(r, sigma)])


def resample(x, t_in, t_out):
    """Linear interpolation along axis 0."""
    x = np.asarray(x, dtype=float)
    idx = np.clip(np.searchsorted(t_in, t_out, side="right") - 1, 0, len(t_in) - 2)
    frac = np.clip((t_out - t_in[idx]) / (t_in[idx + 1] - t_in[idx]), 0.0, 1.0)
    frac = frac.reshape((-1,) + (1,) * (x.ndim - 1))
    return x[idx] * (1 - frac) + x[idx + 1] * frac


def smoothstep(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def rotation_between(a, b):
    """Smallest rotation that turns unit vector a into unit vector b."""
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = np.linalg.norm(v)
    if s < 1e-9:
        return np.eye(3)
    k = v / s
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * kx + (1 - c) * (kx @ kx)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frame_ranges(mask, first_frame=1):
    """Boolean array -> '12-30, 45' in Blender frame numbers."""
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            a, b = start + first_frame, i - 1 + first_frame
            out.append(str(a) if a == b else f"{a}-{b}")
            start = None
    return ", ".join(out)


def convex_hull(pts):
    """Monotone chain; returns hull vertices counter-clockwise."""
    pts = sorted(set(map(tuple, np.round(pts, 5))))
    if len(pts) < 3:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def support_margin(point, pts):
    """Signed distance from point to the hull edge; negative means outside."""
    if len(pts) == 0:
        return float("nan")
    hull = convex_hull(pts)
    if len(hull) < 3:
        return -float(np.min(np.linalg.norm(hull - point, axis=1)))
    a, b = hull, np.roll(hull, -1, axis=0)
    e = b - a
    n = np.stack([-e[:, 1], e[:, 0]], axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return float(np.min(np.einsum("ij,ij->i", n, point - a)))


# ============================================================================
# mocap side: BVH -> paw vectors and trunk / neck / head / tail directions
# ============================================================================
def read_bvh(path):
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    names, parents, offsets, channels = [], [], [], []
    stack, cur, i = [], None, 0
    while True:
        tok = lines[i].split()
        i += 1
        if not tok:
            continue
        if tok[0] in ("ROOT", "JOINT"):
            names.append(tok[1])
            parents.append(stack[-1] if stack else -1)
            offsets.append(None)
            channels.append([])
            cur = len(names) - 1
        elif tok[0] == "End":
            cur = None
        elif tok[0] == "{":
            stack.append(cur)
        elif tok[0] == "}":
            stack.pop()
        elif tok[0] == "OFFSET" and stack[-1] is not None:
            offsets[stack[-1]] = [float(v) for v in tok[1:4]]
        elif tok[0] == "CHANNELS":
            channels[stack[-1]] = tok[2:]
        elif tok[0] == "MOTION":
            break
    n_frames = int(lines[i].split()[1])
    frame_time = float(lines[i + 1].split()[2])
    data = np.array([[float(v) for v in ln.split()] for ln in lines[i + 2:i + 2 + n_frames]])
    return names, parents, np.array(offsets), channels, data, frame_time


def bvh_positions(path):
    """Joint positions per frame with the root pinned at the origin."""
    names, parents, offsets, channels, data, frame_time = read_bvh(path)

    def axis_rot(axis, a):
        c, s = math.cos(a), math.sin(a)
        if axis == "X":
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        if axis == "Y":
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    pos = np.zeros((len(data), len(names), 3))
    for f, row in enumerate(data):
        rots, k = [None] * len(names), 0
        for j in range(len(names)):
            m = np.eye(3)
            for ch in channels[j]:
                if ch.endswith("rotation"):
                    m = m @ axis_rot(ch[0], math.radians(row[k]))
                k += 1
            if parents[j] < 0:
                rots[j] = m
            else:
                rots[j] = rots[parents[j]] @ m
                pos[f, j] = pos[f, parents[j]] + rots[parents[j]] @ offsets[j]
    return {n: pos[:, j] @ DOG2C.T for j, n in enumerate(names)}, frame_time


def dog_features(bvh_path, ref, fps_out):
    joints, frame_time = bvh_positions(bvh_path)
    missing = [n for pair in DOG_LEGS + [DOG_NECK, DOG_HEAD, DOG_TAIL] for n in pair if n not in joints]
    if missing:
        raise SystemExit(f"BVH is missing joints: {missing}")
    j = {n: smooth(p, SMOOTH_DOG) for n, p in joints.items()}
    n_in = len(j[DOG_NECK[0]])

    roots = np.stack([j[r] for r, _ in DOG_LEGS], axis=1)   # (F, 4, 3)
    paws = np.stack([j[p] for _, p in DOG_LEGS], axis=1)
    shoulder, hip = roots[:, :2].mean(1), roots[:, 2:].mean(1)
    fwd = unit(shoulder - hip)
    left = (roots[:, 0] - roots[:, 1]) + (roots[:, 2] - roots[:, 3])
    left = unit(left - np.sum(left * fwd, axis=1, keepdims=True) * fwd)
    trunk = np.stack([fwd, left, np.cross(fwd, left)], axis=2)          # columns = axes

    # Remove the camera-relative heading frame by frame: only the dog's own
    # shape and its tilt against gravity are kept.
    heading = np.arctan2(fwd[:, 1], fwd[:, 0])
    unyaw = np.array([rot_z(-a) for a in heading])
    trunk_h = unyaw @ trunk
    leg = np.einsum("fij,fkj->fki", unyaw, paws - roots)

    def local_dir(pair):
        return unit(np.einsum("fji,fj->fi", trunk, j[pair[1]] - j[pair[0]]))

    neck, muzzle, tail = local_dir(DOG_NECK), local_dir(DOG_HEAD), local_dir(DOG_TAIL)
    elev = lambda d: np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))
    head_rel = elev(muzzle) - elev(neck)
    a, b = ref
    b = min(b, n_in)
    trunk_ref = orthonormalize(trunk_h[a:b].mean(0))
    # Positive means the neck or the tail points higher than it did while standing.
    # On this rig a positive rotation about either handle's X raises it.
    feat_in = {
        "leg": leg,
        "trunk": trunk_h @ trunk_ref.T,
        "neck_up": elev(neck) - elev(neck[a:b]).mean(),
        "tail_up": elev(tail) - elev(tail[a:b]).mean(),
        "head": head_rel - head_rel[a:b].mean(),
    }
    t_in = np.arange(n_in) * frame_time
    t_out = np.arange(int(math.floor(t_in[-1] * fps_out + 1e-6)) + 1) / fps_out
    feat = {k: resample(v, t_in, t_out) for k, v in feat_in.items()}
    feat["trunk"] = np.array([orthonormalize(m) for m in feat["trunk"]])
    feat["leg_ref"] = leg[a:b].mean(0)
    feat["pitch_deg"] = np.degrees(np.arcsin(np.clip(feat["trunk"][:, 2, 0], -1, 1)))
    return feat


# ============================================================================
# robot side: body handle from the paws the side view can actually support
# ============================================================================
def solve_body(feat, stand, fps):
    """In-place retarget.

    A side-view clip has no reliable depth, and this rig's actions do not turn.
    So the two feet of a pair do the same forward/up motion, the stance width
    stays at the standing pose, and the body yaws and rolls nothing. The body
    position comes from whichever pair (front or hind) is still consistent with
    its feet staying put; the other pair's feet slide on the ground.
    """
    del fps
    n = len(feat["leg"])
    r0, p0 = stand["body_rot"], stand["body_pos"]
    hip, foot0 = stand["hip"], stand["foot"]
    u_ref = foot0 - hip
    scale = np.linalg.norm(u_ref, axis=1) / np.linalg.norm(feat["leg_ref"], axis=1)
    delta = (feat["leg"] - feat["leg_ref"][None]) * scale[None, :, None]   # canonical frame

    sym = np.zeros_like(delta)
    side_gap = np.zeros(2)
    mirror = np.array([1.0, -1.0, 1.0])
    for p, (a, b) in enumerate(((0, 1), (2, 3))):
        other = delta[:, b] * mirror
        side_gap[p] = np.linalg.norm(delta[:, a] - other, axis=1).max()
        avg = 0.5 * (delta[:, a] + other)
        avg[:, 1] = 0.0
        sym[:, a], sym[:, b] = avg, avg * mirror
    fade = np.clip(np.arange(n) / START_BLEND, 0.0, 1.0)
    fade = fade * fade * (3 - 2 * fade)          # frame 0 is exactly the standing pose
    leg = u_ref[None] + (sym * fade[:, None, None]) @ C2A.T

    # Nose up is a negative rotation about world +X (the rig's bone +X points to world -X).
    pitch = np.radians(feat["pitch_deg"]) * fade
    c, s = np.cos(pitch), np.sin(pitch)
    tilt = np.zeros((n, 3, 3))
    tilt[:, 0, 0] = 1.0
    tilt[:, 1, 1], tilt[:, 1, 2], tilt[:, 2, 1], tilt[:, 2, 2] = c, s, -s, c
    rot = tilt @ r0

    def vote(f, i):
        r = rot[f]
        return hip[i] - r @ (r0.T @ (hip[i] - p0)) - (leg[f, i] - u_ref[i])

    def est_foot(f, i, pos):
        return pos + rot[f] @ (r0.T @ (hip[i] - p0)) + leg[f, i]

    pair = np.zeros((n, 2, 3))
    for f in range(n):
        v = np.array([vote(f, i) for i in range(4)])
        pair[f, 0], pair[f, 1] = (v[0] + v[1]) / 2, (v[2] + v[3]) / 2

    body, foot = np.zeros((n, 3)), np.zeros((n, 4, 3))
    planted, held = np.ones((n, 4), dtype=bool), np.array([True, True])
    left_at, landed_at = np.full(2, -1), np.full(2, -10 ** 6)
    prev = p0.copy()
    for f in range(n):
        apart = np.linalg.norm(pair[f, 0] - pair[f, 1])
        closer = int(np.argmin(np.linalg.norm(pair[f] - prev, axis=1)))
        if apart < PAIR_JOIN:
            if not held.all():
                landed_at[int(np.flatnonzero(~held)[0])] = f
            held[:] = True
            pos = pair[f].mean(0)
        elif held.all() and apart > PAIR_SPLIT:
            held[:] = False
            held[closer] = True
            left_at[int(np.flatnonzero(~held)[0])] = f
            pos = pair[f, closer]
        elif held.all():
            pos = pair[f, closer]          # diverging, but not enough to call it a step yet
        else:
            pos = pair[f, int(np.flatnonzero(held)[0])]
        body[f], prev = pos, pos
        for i in range(4):
            p = i // 2
            planted[f, i] = held[p]
            if held[p] and not (0 <= f - landed_at[p] < T_BLEND):
                foot[f, i] = foot0[i]
                continue
            tgt = est_foot(f, i, pos)
            tgt[2] = max(tgt[2], foot0[i, 2])
            if not held[p]:
                k = smoothstep((f - left_at[p] + 1) / T_BLEND)
                foot[f, i] = foot0[i] + k * (tgt - foot0[i])
            else:
                k = smoothstep((f - landed_at[p] + 1) / T_BLEND)
                start = est_foot(landed_at[p], i, body[landed_at[p]])
                start[2] = max(start[2], foot0[i, 2])
                foot[f, i] = start + k * (foot0[i] - start)

    steps = []
    for p, legs in enumerate(((0, 1), (2, 3))):
        free = ~planted[:, legs[0]]
        start = None
        for f in list(range(n)) + [n]:
            if f < n and free[f] and start is None:
                start = f
            elif (f == n or not free[f]) and start is not None:
                end = None if f == n else f - 1
                sl = slice(start, n if end is None else end + 1)
                for i in legs:
                    moved = foot[sl, i, :2] - foot0[i, :2]
                    steps.append({"leg": i, "start": start, "end": end,
                                  "move": float(np.linalg.norm(moved, axis=1).max()),
                                  "peak": float((foot[sl, i, 2] - foot0[i, 2]).max())})
                start = None
    return {"rot": rot, "pos": body, "foot": foot, "planted": planted, "steps": steps,
            "floating": ~planted.any(axis=1), "scale": scale, "side_gap": side_gap}


# ============================================================================
# rig access
# ============================================================================
def find_rig():
    for o in bpy.data.objects:
        if o.type == "ARMATURE" and BODY in o.pose.bones and all(h in o.pose.bones for h in FOOT_HANDLES):
            return o
    raise SystemExit("No Sirius armature (handle 整机姿态) found in this file.")


def refresh(scene, frame):
    scene.frame_set(frame)
    for _ in range(3):              # drivers on this rig need a few passes to settle
        bpy.context.view_layer.update()


def action_fcurves(action):
    return [fc for layer in action.layers for strip in layer.strips for bag in strip.channelbags for fc in bag.fcurves]


def handle_frame(pb):
    """Armature-space matrix a handle's location / rotation values are measured in."""
    rest = pb.bone.matrix_local
    if pb.parent is None:
        return np.array(rest)
    return np.array(pb.parent.matrix @ pb.parent.bone.matrix_local.inverted() @ rest)


def read_stand(arm, scene, action):
    """Assign the standing action and read everything the solver needs from it."""
    if not np.allclose(np.array(arm.matrix_world), np.eye(4), atol=1e-6):
        raise SystemExit("The armature object is moved or scaled; reset its object transform first.")
    for pb in arm.pose.bones:       # unkeyed leftovers of a hand-posed file would leak in
        pb.location, pb.scale = (0, 0, 0), (1, 1, 1)
        pb.rotation_euler, pb.rotation_quaternion = (0, 0, 0), (1, 0, 0, 0)
    arm.animation_data.action = action
    arm.animation_data.action_slot = action.slots[0]
    frame = int(action.frame_range[0])
    refresh(scene, frame)
    body = np.array(arm.pose.bones[BODY].matrix)
    return {
        "values": {(fc.data_path, fc.array_index): fc.evaluate(frame) for fc in action_fcurves(action)},
        "body_rot": body[:3, :3], "body_pos": body[:3, 3],
        "body_frame": handle_frame(arm.pose.bones[BODY]),
        "foot": np.array([arm.pose.bones[h].head for h in FOOT_HANDLES]),
        "foot_frame": [handle_frame(arm.pose.bones[h]) for h in FOOT_HANDLES],
        "hip": np.array([arm.pose.bones[f"leg{i}.thigh"].head for i in range(4)]),
    }


def rotation_limits(pb):
    lim = [(-math.inf, math.inf)] * 3
    for c in pb.constraints:
        if c.type == "LIMIT_ROTATION" and not c.mute:
            for k, ax in enumerate("xyz"):
                if getattr(c, f"use_limit_{ax}"):
                    lim[k] = (getattr(c, f"min_{ax}"), getattr(c, f"max_{ax}"))
    return lim


def build_curves(arm, stand, feat, sol, lift):
    """All handle channels of the new action as {(data_path, index): values per frame}."""
    n = len(sol["pos"])
    curves = {key: np.full(n, val) for key, val in stand["values"].items()}
    clamp = {}

    def put(bone, prop, values):
        for k in range(values.shape[1]):
            curves[(f'pose.bones["{bone}"].{prop}', k)] = values[:, k].copy()

    # body handle: position (+ ground lift) and orientation
    inv = np.linalg.inv(stand["body_frame"])
    loc, eul, prev = np.zeros((n, 3)), np.zeros((n, 3)), None
    mode = arm.pose.bones[BODY].rotation_mode
    for f in range(n):
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = sol["rot"][f], sol["pos"][f] + np.array([0.0, 0.0, lift[f]])
        basis = Matrix(inv @ m)
        loc[f] = basis.to_translation()
        prev = basis.to_euler(mode, prev) if prev else basis.to_euler(mode)
        eul[f] = prev
    put(BODY, "location", loc)
    put(BODY, "rotation_euler", eul)

    # foot handles: position only
    for i, h in enumerate(FOOT_HANDLES):
        inv = np.linalg.inv(stand["foot_frame"][i])
        put(h, "location", sol["foot"][:, i] @ inv[:3, :3].T + inv[:3, 3])

    # neck and tail: up/down only. Their sideways swing is depth noise in a side view.
    fade = np.array([smoothstep(f / START_BLEND) for f in range(n)])
    for bone, key in ((NECK, "neck_up"), (TAIL, "tail_up")):
        pb = arm.pose.bones[bone]
        base = stand["values"].get((f'pose.bones["{bone}"].rotation_euler', 0), 0.0)
        lo, hi = rotation_limits(pb)[0]
        raw = base + fade * feat[key]
        curves[(f'pose.bones["{bone}"].rotation_euler', 0)] = np.clip(raw, lo, hi)
        clamp[bone] = float(max(0.0, (lo - raw).max(), (raw - hi).max()))

    # head: nod only, relative to the neck
    pb = arm.pose.bones[HEAD]
    sign = (np.array(pb.bone.matrix_local.to_3x3()).T @ C2A @ np.array([0.0, -1.0, 0.0]))[0]
    key = (f'pose.bones["{HEAD}"].rotation_euler', 0)
    lo, hi = rotation_limits(pb)[0]
    raw = stand["values"].get(key, 0.0) + fade * np.sign(sign) * feat["head"]
    curves[key] = np.clip(raw, lo, hi)
    clamp[HEAD] = float(max(0.0, (lo - raw).max(), (raw - hi).max()))
    return curves, clamp


def write_action(arm, name, curves, first_frame):
    old = bpy.data.actions.get(name)
    if old:
        bpy.data.actions.remove(old)
    action = bpy.data.actions.new(name)
    action.use_fake_user = True
    arm.animation_data.action = action
    fcurves = {}
    for (path, idx), _ in curves.items():
        fcurves[(path, idx)] = action.fcurve_ensure_for_datablock(arm, path, index=idx, group_name=path.split('"')[1])
    update_action(fcurves, curves, first_frame)
    return action, fcurves


def update_action(fcurves, curves, first_frame, only=None):
    for key, values in curves.items():
        if only and not any(o in key[0] for o in only):
            continue
        fc = fcurves[key]
        fc.keyframe_points.clear()
        fc.keyframe_points.add(len(values))
        co = np.empty(2 * len(values))
        co[0::2], co[1::2] = np.arange(len(values)) + first_frame, values
        fc.keyframe_points.foreach_set("co", co)
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
        fc.update()


class GroundProbe:
    """Exact lowest point of the robot's parts, using each part's bone transform."""

    def __init__(self, arm, scene):
        helper = {b.name for c in arm.data.collections_all if c.name in HELPER_COLLECTIONS for b in c.bones}
        dg = bpy.context.evaluated_depsgraph_get()
        per_bone = {}
        for o in scene.objects:
            if o.type != "MESH" or o.parent != arm or o.parent_type != "BONE" or o.hide_render:
                continue
            if o.parent_bone in helper or not len(o.data.vertices):
                continue
            mw = np.array(o.evaluated_get(dg).matrix_world)
            co = np.empty(len(o.data.vertices) * 3, dtype=np.float32)
            o.data.vertices.foreach_get("co", co)
            world = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
            inv = np.linalg.inv(np.array(arm.pose.bones[o.parent_bone].matrix))
            per_bone.setdefault(o.parent_bone, []).append((o.name, world @ inv[:3, :3].T + inv[:3, 3]))
        self.arm, self.bones = arm, []
        for bone, parts in per_bone.items():
            pts = np.concatenate([p for _, p in parts])
            lo, hi = pts.min(0), pts.max(0)
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            ends = np.cumsum([len(p) for _, p in parts])
            self.bones.append((bone, pts, corners, [n for n, _ in parts], ends))
        ang = np.linspace(0, 2 * math.pi, 16, endpoint=False)
        self.dirs = np.stack([np.cos(ang), np.sin(ang)], axis=1)

    def measure(self, skip_prefixes=()):
        """Lowest z, the part it belongs to, and the outline of everything resting on the ground."""
        lowest, owner, contact = math.inf, "", []
        for bone, pts, corners, names, ends in self.bones:
            m = np.array(self.arm.pose.bones[bone].matrix)
            if (corners @ m[2, :3] + m[2, 3]).min() > NEAR_GROUND:
                continue
            z = pts @ m[2, :3] + m[2, 3]
            k = int(np.argmin(z))
            if z[k] < lowest:
                lowest, owner = float(z[k]), names[int(np.searchsorted(ends, k, side="right"))]
            near = z < NEAR_GROUND
            if near.any() and not bone.startswith(tuple(skip_prefixes) or ("\0",)):
                xy = pts[near] @ m[:2, :3].T + m[:2, 3]
                contact.append(xy[np.argmax(xy @ self.dirs.T, axis=0)])
        return lowest, owner, (np.concatenate(contact) if contact else np.zeros((0, 2)))


def evaluate(arm, scene, probe, sol, lift, first_frame):
    n = len(sol["pos"])
    res = {"gap": np.zeros((n, 4)), "lowest": np.zeros(n), "owner": [""] * n,
           "margin": np.zeros(n), "body_err": np.zeros(n), "motor": {}}
    motors = [k for k in arm.keys() if k.startswith("motor leg")]
    res["motor"] = {k: np.zeros(n) for k in motors}
    for f in range(n):
        refresh(scene, first_frame + f)
        arm_eval = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
        for i, h in enumerate(FOOT_HANDLES):
            reached = np.array(arm.pose.bones[f"leg{i}.foot-clevis"].head)
            res["gap"][f, i] = np.linalg.norm(reached - np.array(arm.pose.bones[h].head))
        res["lowest"][f], res["owner"][f], contact = probe.measure()
        com = np.array(arm.pose.bones[COM_BONE].head)[:2]
        res["margin"][f] = support_margin(com, contact)
        want = sol["pos"][f] + np.array([0.0, 0.0, lift[f]])
        res["body_err"][f] = np.linalg.norm(np.array(arm.pose.bones[BODY].matrix)[:3, 3] - want)
        for k in motors:
            res["motor"][k][f] = arm_eval[k]
    return res


# ============================================================================
# report and preview
# ============================================================================
def write_report(path, args, feat, sol, res, lift, clamp, stand, fps, first_frame):
    n = len(sol["pos"])
    sec = lambda fr: (fr - first_frame) / fps
    out = [f"Sirius 动捕转换检查：{args.name}",
           f"来源：{args.bvh}",
           f"共 {n} 帧（第 {first_frame} 到 {first_frame + n - 1} 帧，每秒 {fps:g} 帧，{n / fps:.2f} 秒）",
           "腿长换算（狗的腿长换成 Sirius 的腿长）：" + "、".join(f"{LEG_LABEL[i]} {sol['scale'][i]:.3f}" for i in range(4)),
           f"左右两条前腿在视频里最多差 {sol['side_gap'][0] * 100:.0f} 厘米，两条后腿最多差 {sol['side_gap'][1] * 100:.0f} 厘米。"
           "这段是侧面拍的，左右方向的深度不可靠，所以同一对脚用了平均值，两只前脚做一样的动作，两只后脚也一样，机身不转弯。",
           ""]
    nose = sol["rot"] @ (stand["body_rot"].T @ np.array([0.0, -1.0, 0.0]))     # body forward axis per frame
    pitch = np.degrees(np.arcsin(np.clip(nose[:, 2], -1, 1)))
    k = int(np.argmax(np.abs(pitch)))
    out += ["【机身】",
            f"抬头最大的一帧是第 {k + first_frame} 帧：Sirius 机身抬头 {pitch[k]:.1f} 度，视频里的狗同一时刻是 {feat['pitch_deg'][k]:.1f} 度。",
            f"机身最低时比站姿低 {(stand['body_pos'][2] - (sol['pos'][:, 2] + lift).min()) * 100:.1f} 厘米。",
            f"为了不让零件穿到地面以下，机身最多被整体抬高了 {lift.max() * 100:.1f} 厘米"
            + (f"（第 {frame_ranges(lift > 0.0005, first_frame)} 帧）。" if lift.max() > 0.0005 else "。"),
            ""]
    out.append("【迈步】")
    if not sol["steps"]:
        out.append("四只脚全程没有离开落点。")
    for s in sol["steps"]:
        end = f"第 {s['end'] + first_frame} 帧落地" if s["end"] is not None else "到结尾还没落地"
        how = "贴着地面挪了" if s["peak"] < 0.005 else "挪了"
        lift = "" if s["peak"] < 0.005 else f"，最高离地 {s['peak'] * 100:.1f} 厘米"
        out.append(f"{LEG_LABEL[s['leg']]}脚：第 {s['start'] + first_frame} 帧离开落点，{end}，{how} {s['move'] * 100:.1f} 厘米{lift}。")
    end_off = np.linalg.norm(sol["foot"][-1, :, :2] - stand["foot"][:, :2], axis=1)
    out.append("结尾时每只脚离标准站姿落点的距离：" + "、".join(f"{LEG_LABEL[i]} {end_off[i] * 100:.1f} 厘米" for i in range(4)))
    if sol["floating"].any():
        out.append(f"四只脚同时离地的帧：{frame_ranges(sol['floating'], first_frame)}（这些帧机身位置没有依据，只是保持不动）。")
    out.append("")

    out.append("【做不到的帧】")
    bad_any = False
    for i in range(4):
        bad = res["gap"][:, i] > REACH_TOL
        if bad.any():
            bad_any = True
            out.append(f"{LEG_LABEL[i]}脚够不到手柄：第 {frame_ranges(bad, first_frame)} 帧，最多差 {res['gap'][:, i].max() * 100:.1f} 厘米。")
    below = res["lowest"] < -GROUND_TOL
    if below.any():
        bad_any = True
        k = int(np.argmin(res["lowest"]))
        out.append(f"有零件低于地面：第 {frame_ranges(below, first_frame)} 帧，最深 {-res['lowest'][k] * 100:.1f} 厘米"
                   f"（第 {k + first_frame} 帧，零件 {res['owner'][k]}）。")
    missing = np.isnan(res["margin"])
    if missing.any():
        bad_any = True
        out.append(f"这些帧没有零件贴到地面，支撑范围没法算：第 {frame_ranges(missing, first_frame)} 帧。")
    tip = (~missing) & (res["margin"] < 0)
    if tip.any():
        bad_any = True
        out.append(f"重心落点出了支撑范围：第 {frame_ranges(tip, first_frame)} 帧，最多出去 {-np.nanmin(res['margin']) * 100:.1f} 厘米。")
    if (res["body_err"] > 0.001).any():
        bad_any = True
        out.append(f"机身手柄没有到达要求的位置：第 {frame_ranges(res['body_err'] > 0.001, first_frame)} 帧。")
    for bone, over in clamp.items():
        if over > math.radians(0.5):
            bad_any = True
            out.append(f"手柄「{bone}」顶到限位，视频里的幅度比限位多 {math.degrees(over):.0f} 度，已经按限位截住。")
    if not bad_any:
        out.append("没有。每一帧脚都够得到、没有零件低于地面、重心落点都在支撑范围内。")
    out.append("")

    out.append("【腿部电机转角范围（度）】")
    for i in range(4):
        parts = []
        for joint in ("hip", "thigh", "knee"):
            v = np.degrees(res["motor"].get(f"motor leg{i}.{joint}", np.zeros(1)))
            parts.append(f"{joint} {v.min():.0f}~{v.max():.0f}")
        out.append(f"{LEG_LABEL[i]}：" + "，".join(parts))
    out += ["", "【这一版没有做的】",
            "腰、骨盆、双耳、颌保持标准站姿的数值，没有跟着视频动。",
            "机身只做抬头和低头，不转弯，也不左右歪。颈和尾也只跟着上下摆。",
            "结尾就是视频的最后一帧，没有再加一段回到标准站姿的过渡。",
            "只检查了几何，没有检查电机力矩和速度。"]
    text = "\n".join(out)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print("\n" + text + "\n")


def render_preview(scene, directory, first_frame, n):
    os.makedirs(directory, exist_ok=True)
    arm = find_rig()
    for o in scene.objects:
        if o.type == "MESH" and o.parent != arm:
            o.hide_render = True
    mesh = bpy.data.meshes.new("preview_ground")
    mesh.from_pydata([(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)], [], [(0, 1, 2, 3)])
    scene.collection.objects.link(bpy.data.objects.new("preview_ground", mesh))
    cam = bpy.data.objects.new("preview_camera", bpy.data.cameras.new("preview_camera"))
    scene.collection.objects.link(cam)
    az, el, dist = 0.0, math.radians(8), 1.35
    target = np.array([0.0, -0.01, 0.12])
    direction = np.array([math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), math.sin(el)])
    cam.location = target + dist * direction
    cam.rotation_euler = Vector(-direction).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = 50
    scene.camera = cam
    r = scene.render
    r.engine = "BLENDER_WORKBENCH"
    r.resolution_x, r.resolution_y, r.resolution_percentage = 960, 540, 100
    r.use_stamp, r.use_stamp_frame = True, True
    for attr in ("use_stamp_date", "use_stamp_time", "use_stamp_render_time", "use_stamp_camera", "use_stamp_scene",
                 "use_stamp_filename", "use_stamp_memory", "use_stamp_hostname", "use_stamp_lens", "use_stamp_marker",
                 "use_stamp_frame_range", "use_stamp_note", "use_stamp_sequencer_strip"):
        if hasattr(r, attr):
            setattr(r, attr, False)
    r.stamp_font_size = 24
    if hasattr(r.image_settings, "media_type"):
        r.image_settings.media_type = "IMAGE"
    r.image_settings.file_format = "PNG"
    r.filepath = os.path.join(directory, "f_")
    scene.frame_start, scene.frame_end = first_frame, first_frame + n - 1
    bpy.ops.render.render(animation=True)


# ============================================================================
def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bvh", required=True, help="MoCapAnything BVH export of a quadruped")
    ap.add_argument("--out", required=True, help="where to save the copy of the Sirius file")
    ap.add_argument("--name", required=True, help="name of the new action")
    ap.add_argument("--stand", default="站姿 · 标准站姿", help="library action used as the standing reference")
    ap.add_argument("--ref", default="0:10", help="mocap frames where the animal stands still, as first:last")
    ap.add_argument("--render", default="", help="folder for preview frames (optional)")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    out_path = os.path.abspath(args.out)
    if bpy.data.filepath and os.path.normcase(out_path) == os.path.normcase(os.path.abspath(bpy.data.filepath)):
        raise SystemExit("--out is the file that is open. Choose another path; the source file is never overwritten.")
    stand_action = bpy.data.actions.get(args.stand)
    if stand_action is None:
        raise SystemExit(f"Standing action not found: {args.stand}")

    scene = bpy.context.scene
    fps = scene.render.fps / scene.render.fps_base
    arm = find_rig()
    first_frame = 1
    a, b = (int(v) for v in args.ref.split(":"))

    feat = dog_features(args.bvh, (a, b), fps)
    stand = read_stand(arm, scene, stand_action)
    probe = GroundProbe(arm, scene)
    sol = solve_body(feat, stand, fps)
    n = len(sol["pos"])

    lift = np.zeros(n)
    curves, clamp = build_curves(arm, stand, feat, sol, lift)
    action, fcurves = write_action(arm, args.name, curves, first_frame)
    res = evaluate(arm, scene, probe, sol, lift, first_frame)
    for _ in range(6):              # nothing may go under the ground: raise the body where it does
        need = np.maximum(0.0, -res["lowest"])
        if need.max() < GROUND_TOL / 2:
            break
        spread = np.array([need[max(0, f - 2):f + 3].max() for f in range(n)])
        lift = lift + np.maximum(smooth(spread, 1.5), need)
        curves, clamp = build_curves(arm, stand, feat, sol, lift)
        update_action(fcurves, curves, first_frame, only=(BODY,))
        res = evaluate(arm, scene, probe, sol, lift, first_frame)

    scene.frame_start, scene.frame_end = first_frame, first_frame + n - 1
    refresh(scene, first_frame)
    bpy.ops.wm.save_as_mainfile(filepath=out_path, copy=True)
    print(f"saved {out_path}")
    write_report(os.path.splitext(out_path)[0] + ".report.txt", args, feat, sol, res, lift, clamp, stand, fps, first_frame)
    if args.render:
        render_preview(scene, os.path.abspath(args.render), first_frame, n)


if __name__=="__main__":
    main()
