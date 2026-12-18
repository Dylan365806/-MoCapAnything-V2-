"""Dog gait diagnostics. Positions remain in glTF units, Y up."""
import csv
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d

from foot_root import ranges


def local_gains(windows, n, base, fps):
    """Only follow changes in parallax when several paws agree locally."""
    t,leg,ratio = np.asarray(windows).T
    centers = np.arange(0,n,max(1,round(.25*fps)))
    local = np.full(len(centers),base,dtype=float)
    for k,a in enumerate(centers):
        left = np.searchsorted(t,a-.5*fps)
        right = np.searchsorted(t,a+.5*fps,side="right")
        q = ratio[left:right]
        if len(q)<8 or len(set(leg[left:right]))<3:
            continue
        middle = np.median(q)
        if np.median(abs(q-middle))<.10:
            local[k] = np.clip((1+4*middle)/5,base-.12,base+.12)
    if np.ptp(np.percentile(local,[10,90]))<.08:
        return None
    return np.interp(np.arange(n),centers,gaussian_filter1d(local,1.))


def foot_plane(obs, camera, xy, score, p, h, valid, duplicate, scale, forward):
    """Check local road flow against long, low backstrokes in the source.

    A foreground verge can dominate textured patches while moving at
    another depth. Require agreement across limbs *before* classifying
    contacts. No feedback from IK, locked paws or the edited intervals.
    """
    info = obs["camera_info"]
    info.update(foot_gain=1., gain_windows=0, gain_paws=0)
    info.pop("foot_gain_track",None)
    fps, size = obs["fps"], obs["stature"]
    span = scale*size
    seen = np.flatnonzero(valid & ~duplicate)
    if (info["plane"]!="地面" or len(seen)<max(12,1.5*fps) or
            info["ground_coverage"]<.85 or not np.any(camera)):
        return camera
    # A common image pan is not a depth conflict. Require strong parallax,
    # a side view, and a consistent pan before using paw motion as a cue.
    paired = np.array([(r["camera"][0], r["ground_flow"][0]) for r in obs["frames"]
                       if r.get("camera") and r.get("ground_flow")])
    if len(paired)<.6*len(seen) or np.median(abs(forward[seen,0]))<.85:
        return camera
    far, near = paired.T
    if (np.sum(abs(far))>.7*np.sum(abs(near)) or
            abs(near.sum())<.9*np.sum(abs(near))):
        return camera
    bottom = np.array([sum(r["subject"]["box"][1::2]) if r["subject"] else 0
                       for r in obs["frames"]])
    low = (score>.45) & (h-h.min(1,keepdims=True)<.12*size)
    low &= (bottom[:,None]-xy[:,:,1]<.075*span)
    duration = max(3,round(.18*fps))
    ratios = [[] for _ in range(4)]
    centers = []
    windows = []
    for index,a in enumerate(seen):
        last = np.searchsorted(seen,a+duration)
        if last>=len(seen) or last-index<2:
            continue
        b = seen[last]
        frame = seen[index:last+1]
        dx = camera[b,0]-camera[a,0]
        if b-a>duration+2 or abs(dx)<.08*span or np.any(np.diff(frame)>3):
            continue
        if not all(info["measured"][k] for k in frame[1:]):
            continue
        # A turning camera or changing gait cannot supply a single ratio.
        if np.any(np.diff(camera[frame,0])*np.sign(dx)<0):
            continue
        for j in np.flatnonzero(low[frame].all(axis=0)):
            if (p[b,j,0]-p[a,j,0])*np.sign(dx)<.035*size:
                continue
            v = xy[frame,j]-xy[a,j]
            if np.ptp(v[:,1]-camera[frame,1])>.032*span:
                continue
            gain = v[-1,0]/dx
            offset = v[:,0]-gain*(camera[frame,0]-camera[a,0])
            if abs(offset).max()>.03*span or not .45<gain<1.55:
                continue
            ratios[j].append(gain)
            centers.append(a)
            windows.append(((a+b)/2,j,gain))
    samples = [np.median(v) for v in ratios if len(v)>=3]
    info.update(gain_windows=len(centers),gain_paws=len(samples))
    if (len(centers)<12 or len(samples)<3 or np.ptp(centers)<.5*len(valid)):
        return camera
    gain = float(np.median(samples))
    values = np.concatenate(ratios)
    if (.7<gain<1.3 and abs(1-gain)>.05 and np.ptp(samples)<.16 and
            np.median(abs(values-gain))<.12):
        # Keep one vote for the raw ground measurement. The tip rolls
        # at toe-off and can move relative to the actual contact point.
        gain = (1.+len(samples)*gain)/(len(samples)+1)
        info.update(foot_gain=gain)
        camera = camera.copy()
        track = local_gains(windows,len(camera),gain,fps)
        if track is None:
            camera[:,0] *= gain
        else:
            # Scale increments, never positions. Even with a variable gain
            # an exact repeated exposure must add zero camera travel.
            info["foot_gain_track"] = track.tolist()
            camera[:,0] = np.cumsum(np.diff(camera[:,0],prepend=0)*track)
    return camera


def refine_tracking_inertia(delta, com, identity, accel, stance_edges, forward,
                            valid, flight, stature, fps):
    # The camera observes only side-to-side translation. Keep Y and depth intact.
    step = np.diff(delta[:, 0])
    if len(step) < 4 or np.percentile(abs(step), 80) <= .13 * stature:
        return
    # Backsteps, stops, takeoffs and landings are not evidence of camera jitter.
    x = delta[:, 0] + com[:, 0]
    moving = (step * forward[:-1, 0] * fps > stature) & (step * np.diff(x) > 0)
    safe = valid.copy()
    safe[:-1] &= moving
    safe[1:] &= moving
    if flight is not None:
        safe &= np.convolve(np.pad(flight > 0, 2), np.ones(5), "valid") == 0
    # Fix the ends of each continuous run and avoid smoothing across protected frames.
    inner = safe[:-2] & safe[1:-1] & safe[2:]
    free = np.flatnonzero(inner) + 1
    if not len(free):
        return
    starts, ends, _ = np.asarray(stance_edges).T
    contact = (identity[ends] - identity[starts])[:, free]
    curvature = accel[inner]
    part = curvature[:, free]
    # Solve for a small correction to the visual fit, penalizing any change
    # in accumulated displacement between each stance's first and last frames.
    normal = sparse.eye(len(free)) + 4 * (part.T @ part + contact.T @ contact)
    shift = sparse.linalg.spsolve(normal.tocsc(), -4 * (part.T @ (curvature @ x)))
    if np.isfinite(shift).all():
        # A short step next to a spike must keep its original direction.
        change = np.zeros(len(delta))
        change[free] = shift
        ratio = np.diff(change) / np.where(moving, step, 1.)
        gain = min(1., .035 * stature / max(abs(shift).max(), 1e-10),
                   .5 / max(-ratio.min(), 1e-10))
        delta[:, 0] += gain * change


def _foot_simplex(relative, allowed, prior):
    """Fit all nonempty faces of a four-foot simplex. Geometry in stature units."""
    best = np.full(len(relative), np.inf)
    out = np.zeros_like(prior)
    ridge = .025**2
    for subset in range(1, 16):
        cols = np.flatnonzero(subset & (1 << np.arange(4)))
        rows = np.flatnonzero(allowed[:, cols].all(axis=1))
        if not len(rows):
            continue
        ix = np.ix_(rows, cols)
        p = relative[ix]
        # On this face, solve (PP' + ridge I) w = ridge prior + lambda 1
        # and choose lambda to enforce sum(w)=1. Ridge handles coincident paws.
        gram = p @ p.transpose(0, 2, 1) + ridge*np.eye(len(cols))
        rhs = np.stack((ridge*prior[ix], np.ones_like(prior[ix])), axis=2)
        x, y = np.linalg.solve(gram, rhs).transpose(2, 0, 1)
        w = x + y*((1-x.sum(axis=1))/y.sum(axis=1))[:, None]
        possible = (w >= -1e-9).all(axis=1)
        w = np.maximum(w, 0)
        w /= w.sum(axis=1, keepdims=True)
        candidate = np.zeros_like(out[rows])
        candidate[:, cols] = w
        diff = (p*w[:, :, None]).sum(axis=1)
        cost = (diff**2).sum(axis=1) + ridge*((candidate-prior[rows])**2).sum(axis=1)
        improve = possible & (cost < best[rows])
        best[rows[improve]] = cost[improve]
        out[rows[improve]] = candidate[improve]
    return out


def support_distribution(d, obs, meters_per_unit=None):
    """Infer conditional support shares among planted paws, never measured forces.

    Y up, XZ distances in model units. Invalid rows have zero shares and null
    error. Quality is a review heuristic, not a calibrated probability.
    """
    com = np.asarray(d["final"]["com"], float)
    feet = np.asarray(d["feet_world"], float)
    h = np.asarray(d["sole_height"], float)
    states = np.asarray(d["states"])
    conf = np.asarray(d["solve_weight"] if "solve_weight" in d else d["score"], float)
    n, size, fps = len(com), float(obs["stature"]), float(obs["fps"])
    if not np.isfinite([size, fps]).all() or min(size, fps) <= 0:
        raise ValueError("需要有效的模型高度和帧率")
    valid = np.asarray(d["valid"], bool) & np.isfinite(com).all(axis=1)
    repeat = np.asarray(d["duplicate"], bool)
    stable = states == 2
    allowed = stable & valid[:, None] & np.isfinite(feet).all(axis=2)
    allowed &= np.isfinite(conf) & (conf > 0) & (np.abs(h) <= .05*size)
    solved = allowed.any(axis=1)
    reliable = np.where(allowed, np.clip(conf, 0, 1)/(1+(h/(.03*size))**2), 0.)
    pos = np.where(allowed[:, :, None], feet[:, :, [0, 2]], 0.)
    target = np.where(valid[:, None], com[:, [0, 2]], 0.)
    dynamic = np.zeros(n, bool)
    ballistic = np.zeros(n, bool)
    if meters_per_unit is not None:
        scale = float(meters_per_unit)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("物理标定必须为正的米/模型单位")
        # Local quadratic acceleration. Never mix missing/repeated images
        # into derivatives. Approximate point mass, neglect angular momentum.
        r = max(2, round(.10*fps))
        if 2*r < n and d.get("camera_ok", True):
            t = np.arange(-r, r+1)/fps
            kernel = t*t - np.mean(t*t)
            kernel *= 2*scale/np.dot(kernel, kernel)
            windows = np.lib.stride_tricks.sliding_window_view(com, len(t), axis=0)
            a = windows @ kernel
            clean = np.lib.stride_tricks.sliding_window_view(valid & ~repeat, len(t)).all(axis=1)
            if d.get("mode")=="跟随机位":
                measured = ~np.array(obs["camera_info"]["interpolated"], bool)
                clean &= np.lib.stride_tricks.sliding_window_view(measured, len(t)).all(axis=1)
            vertical = 9.81 + a[:, 1]
            ballistic[r:-r] = clean & solved[r:-r] & (vertical <= .25*9.81)
            use = clean & solved[r:-r] & (vertical > .25*9.81) & (com[r:-r, 1] > 0)
            dynamic[r:-r] = use
            target[dynamic] -= (com[dynamic, 1]/vertical[use])[:, None]*a[use][:, [0, 2]]

    # Ease entry and departure for ambiguous multi-paw stances. Mask *after*
    # filtering, so no temporal smoothing can carry a load into swing/flight.
    prior = reliable*gaussian_filter1d(allowed.astype(float), .06*fps, axis=0, mode="nearest")
    prior /= np.maximum(prior.sum(axis=1, keepdims=True), 1e-12)
    share = _foot_simplex((pos-target[:, None])/size, allowed, prior)
    center = (pos*share[:, :, None]).sum(axis=1)
    error = np.linalg.norm(center-target, axis=1)
    count = allowed.sum(axis=1)
    uncertain = ((states < 0) | (states == 1) | (stable & ~allowed)).any(axis=1)
    quality = (reliable*share).sum(axis=1)/(1+(error/(.1*size))**2)
    quality *= np.where(repeat, .35, 1.)*np.where(uncertain, .5, 1.)
    quality *= np.where(count == 1, .35, np.where(count == 4, .7, 1.))
    # Coincident contact centers cannot resolve which paw bears the load.
    pairs = np.triu_indices(4, k=1)
    close = np.linalg.norm(pos[:, pairs[0]]-pos[:, pairs[1]], axis=2) < .04*size
    ambiguous = (close & allowed[:, pairs[0]] & allowed[:, pairs[1]]).any(axis=1)
    quality *= np.where(ambiguous | ballistic, .25, 1.)
    if not d.get("camera_ok", True):
        quality *= .6
    status = np.full(n, "静态投影", dtype=object)
    status[dynamic] = "动态近似"
    status[quality < .4] = "低可信待核"
    status[count == 1] = "单足待核"
    status[uncertain] = "接触待核"
    status[error > .1*size] = "投影偏离待核"
    status[ballistic] = "加速度待核"
    status[~solved] = "无可靠支撑"
    status[~solved & uncertain] = "支撑未知"
    status[~valid] = "观测缺失"
    return dict(support_share=share, support_quality=np.clip(quality, 0, 1),
                support_status=status, support_valid=solved, support_center=center,
                support_target=target, support_dynamic=dynamic,
                support_error=[float(e) if ok else None for e, ok in zip(error, solved)])


def distance_scale(d, obs, calibration):
    """Convert horizontal travel to metres from an independently known baseline."""
    if calibration is None:
        return None
    start, end, distance = calibration
    if distance is None or not np.isfinite(distance) or distance < 0:
        raise ValueError("标定距离请填正数，填 0 取消标定。")
    if distance == 0:
        return None
    root = np.asarray(d["final"]["root"])[:, [0, 2]]
    if any(v is None or not np.isfinite(v) or int(v)!=v for v in (start,end)):
        raise ValueError("标定帧号须为整数。")
    start, end = int(start), int(end) or len(root)
    if not 1 <= start < end <= len(root):
        raise ValueError(f"标定范围须在 1–{len(root)} 帧内，起帧须早于止帧。")
    a,b = start-1,end-1
    if not (d["valid"][a] and d["valid"][b]):
        raise ValueError("标定端点有遮挡，请选主体清晰的帧。")
    path = root[a:b+1]
    span = float(np.linalg.norm(path[-1]-path[0]))
    length = np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
    if span < .5*obs["stature"] or span < .85*length:
        raise ValueError("标定段过短或有明显折返，请选较长的直线行进段。")
    if np.any(d["cyclic"][a:b+1]):
        raise ValueError("原地循环缺少实地位移，请用实地行进片段标定。")
    return dict(first=start, last=end, meters=float(distance), units=span,
                meters_per_unit=float(distance)/span)


def strides(d, obs, paws, scale):
    """Measure horizontal distances between successive same-paw stance starts."""
    states = d["states"]
    obs_ok = d["valid"] & ~d["duplicate"]
    fps = obs["fps"]
    events = []
    for j, name in enumerate(paws):
        last = None
        released = 0
        for a,b in ranges(states[:,j]==2):
            # Reject truncated initial support, split stances, and occlusions
            # that have no positive evidence of a swing.
            gap = obs_ok[released:a]
            swung = (states[released:a,j]==0) & gap
            released = b
            if not swung.any():
                if gap.sum()>2:
                    last = None
                continue
            actual = np.flatnonzero(obs_ok[a:b] & (d["solve_weight"][a:b,j]>.23))
            if len(actual)<2:
                last = None
                continue
            touch = a+int(actual[0])
            if last is not None and (touch-last)/fps >= .16:
                p = d["feet_world"][[last,touch],j][:,[0,2]]
                delta = p[1]-p[0]
                length = float(np.linalg.norm(delta))
                along = float(delta @ d["forward"][last])
                flags = []
                if not d["valid"][last:touch+1].all():
                    flags.append("含观测缺失")
                if d["mode"]=="跟随机位" and any(obs["camera_info"]["interpolated"][last:touch+1]):
                    flags.append("含镜头估补")
                if not d["camera_ok"] or d["cyclic"][last:touch+1].any():
                    flags.append("行程推算")
                short = length<.15*obs["stature"]
                if short:
                    flags.append("短移")
                events.append(dict(paw=name, first=last+1, last=touch+1,
                                   seconds=(touch-last)/fps, stride=length, along=along,
                                   meters=None if scale is None else length*scale,
                                   included=not short,
                                   review="、".join(flags) or "候选"))
                if short and swung.sum()==1:
                    # A brief false release followed by a re-lock in the
                    # same location must not reset the original touchdown.
                    continue
            last = touch
    events.sort(key=lambda r:r["first"])
    # A missed touchdown can double the apparent stride. Keep the raw
    # interval for review, without counting it in the stride statistic.
    durations = [row["seconds"] for row in events if row["included"]]
    typical = np.median(durations) if len(durations)>=6 else None
    for row in events:
        if not row["included"]:
            continue
        flag = ""
        if typical is not None:
            if row["seconds"] > 1.55*typical:
                flag = "疑似漏步"
            elif row["seconds"] < .55*typical:
                flag = "周期偏短"
        elif row["seconds"] > 1.8:
            flag = "间隔长"
        if flag:
            row["included"] = False
            row["review"] = flag if row["review"]=="候选" else row["review"]+"、"+flag
    return events


def gait_metrics(d, obs, paws, calibration=None):
    metric = distance_scale(d, obs, calibration)
    scale = metric["meters_per_unit"] if metric else None
    d.update(metric=metric, strides=strides(d, obs, paws, scale))
    d.update(support_distribution(d, obs, scale))


def write_strides(path, d):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["爪","上次踩稳起帧","本次踩稳起帧","周期秒","跨步长模型单位",
                    "沿起始朝向有符号投影","跨步长米","复核","计入中位数"])
        for row in d["strides"]:
            w.writerow([row[k] for k in ("paw","first","last","seconds","stride",
                                         "along","meters","review","included")])
