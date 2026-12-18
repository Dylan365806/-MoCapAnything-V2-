"""Uncropped source observations and a confidence-weighted Dog root solve."""
from pathlib import Path
import csv
import json
import tempfile
import zipfile
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw
import imageio_ffmpeg
from pygltflib import GLTF2
from scipy import sparse
from scipy.ndimage import gaussian_filter1d, percentile_filter
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from scipy.sparse.linalg import lsqr

from body_review import skeleton, summary_ranges, WEIGHTS, FONTS, BLUE, GOLD, GREEN, RED, WHITE, MUTED
from foot_root import DEFAULT_FEET, available_runs, export_root, ranges, sole_tracks
from paw_review import load_context, lk, frame_at, edit_rows, edited
from source_gait import foot_plane, refine_tracking_inertia, gait_metrics, write_strides
from source_timing import (running_view, exposure_camera, temporal_paws, timed_contact,
                           reachable_window, coupled_contact_motion, write_windows)

MODES = ["自动判断", "固定机位", "跟随机位", "原地循环", "仅原始预测"]
PAWS = ["左前", "右前", "左后", "右后"]


def image_and_mask(path):
    # SAM exports original RGB with a separate alpha channel. Retain the background
    # for motion compensation and measure in a single, uncropped coordinate system.
    with Image.open(path) as img:
        w, h = img.size
        size = (min(640, w), round(min(640, w)*h/w))
        alpha = None
        if "A" in img.getbands():
            alpha = np.asarray(img.getchannel("A").resize(size)) > 127
            rgb = np.asarray(img.convert("RGB").resize(size, Image.Resampling.BILINEAR))
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        else:
            raw = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4 if w >= 2560 else cv2.IMREAD_COLOR)
            if raw is None:
                raise ValueError("原片抽帧无法读取。")
            frame = cv2.resize(raw, size, interpolation=cv2.INTER_AREA)
    return frame, alpha


def silhouette(frame, alpha):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    segmented = alpha is not None and .004 < alpha.mean() < .94
    if segmented:
        mask = alpha.astype(np.uint8)
    else:
        # Older exports can have no alpha. Only use a separated foreground on
        # a relatively plain backdrop. Suppress neutral cast shadows.
        threshold, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        if np.mean(np.r_[mask[0], mask[-1], mask[:,0], mask[:,-1]]) > .5:
            mask = 1-mask
        elif threshold > 120 and mask.any() and np.percentile(np.ptp(frame,axis=2)[mask>0],85) > 20:
            mask[(gray > threshold*.40) & (np.ptp(frame,axis=2)<24)] = 0
            mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    k = 1+np.argmax(stats[1:,4])
    x,y,w,h,area = stats[k]
    if min(w,h)<24 or area<.003*gray.size or area>.92*gray.size:
        return None
    if not segmented and (w>.96*gray.shape[1] or h>.96*gray.shape[0] or area<.43*mask.sum()
                          or (x==0 and y==0)):
        return None
    m = (labels==k).astype(np.uint8)
    dist = cv2.distanceTransform(m,cv2.DIST_L2,5)
    cy,cx = np.where(dist>.42*dist.max())
    if len(cx)<25:
        return None
    # Two thick sections of the torso, independent of left/right leg identity.
    sections = []
    for u in np.percentile(cx,[9,91]):
        cols = abs(cx-u)<=max(3,w*.045)
        sections.append([float(u),float(np.median(cy[cols]))])
    low = np.where(m.any(0), len(m)-1-np.argmax(m[::-1],0), 0)
    tips,_ = find_peaks(np.pad(low,1),distance=max(3,w*.03),prominence=max(2,h*.018))
    paws = [[int(u),int(low[u])] for u in tips-1 if low[u]>np.median(cy)+.12*h]
    moments = cv2.moments(m, binaryImage=True)
    centroid = [moments[name]/moments["m00"] for name in ("m10","m01")]
    return dict(box=[int(i) for i in (x,y,w,h)], torso=sections, centroid=centroid, tips=paws,
                mask="SAM" if segmented else "contrast")


def camera_shift(prev, gray, box):
    x,y,w,h = box
    mask = np.full_like(prev,255)
    cv2.rectangle(mask,(x-14,y-14),(x+w+14,y+h+14),0,-1)
    mask[int(.89*len(mask)):] = 0
    features = cv2.goodFeaturesToTrack(prev,180,.015,9,mask=mask)
    if features is None or len(features)<12:
        return None
    start = features[:,0]
    with np.errstate(invalid="ignore",over="ignore"):
        end,score = lk(prev,gray,start)
    good = score>.56
    if good.sum()<12:
        return None
    flow = (end-start)[good]
    middle = np.median(flow,axis=0)
    agree = np.linalg.norm(flow-middle,axis=1)<2.5
    if agree.mean()<.65 or np.ptp(start[good][agree,0])<.32*gray.shape[1]:
        return None
    return np.median(flow[agree],axis=0).tolist()


def ground_shift(previous,current,mask,bottom):
    # Track small road patches close to paw level. Background features on
    # distant buildings undergo a different displacement in a tracking shot.
    h,w=previous.shape
    limit=min(w//4,140)
    near=int(bottom)
    hits=[]
    for y in range(min(h-9,near+16),max(8,near-int(.228*h)),-10):
        for x in range(25,w-23,36):
            if mask[y-7:y+8,x-18:x+19].mean()>.02:continue
            a=previous[y-7:y+8,x-18:x+19]
            if np.std(a)<3 or np.abs(np.diff(a.astype(float),axis=1)).mean()<1.1:continue
            x0=max(0,x-18-limit)
            y0=max(0,y-14)
            b=current[y0:y+15,x0:x+19+limit]
            corr=cv2.matchTemplate(b,a,cv2.TM_CCOEFF_NORMED)
            _,value,_,(ix,iy)=cv2.minMaxLoc(corr)
            if value<.70:continue
            corr[:,max(0,ix-5):ix+6]=0
            if corr.max()>value-.025:continue
            hits.append((x,y,ix+x0+18-x,iy+y0+7-y,value))
    if len(hits)<3:return None
    pts=np.asarray(hits)
    x,y,dx,dy,q=pts.T
    # Approximate parallax by an affine function of row on the local road.
    # Try several pairs and retain only a spatially distributed consensus.
    a,b=np.triu_indices(len(y),1)
    ok=abs(y[a]-y[b])>=12
    a,b=a[ok],b[ok]
    slope=np.r_[0,(dx[a]-dx[b])/(y[a]-y[b])]
    offset=np.r_[np.median(dx),dx[a]]+slope*(near-np.r_[near,y[a]])
    err=np.abs(offset[:,None]+slope[:,None]*(y-near)-dx)
    good=(err<2.4+.045*np.abs(dx))&(abs(dy-np.median(dy))<4)
    fits=good@((q-.55)*np.exp(-np.abs(y-near)/34))
    best=fits.argmax()
    support=good[best]
    if support.sum()<3 or np.ptp(x[support])<.22*w or fits[best]<.39:return None
    keep=support & (abs(y-near)<27)
    if not keep.any() and (support.sum()<5 or abs(y[support]-near).min()>.19*h):return None
    if abs(slope[best])>.04+.010*abs(np.median(dx[support])) or not keep.any():
        return [float(np.median(dx[support])),float(np.median(dy[support]))]
    vy=np.median(dy[support])
    vx=np.median((dx-slope[best]*(y-near))[support])
    return [float(vx),float(vy)]


def observe(files, fps):
    if len(files)<4 or not fps or not 1<=fps<=240:
        raise ValueError("原片至少需要 4 帧且帧率可核实。请核对原片帧率。")
    prev, last_box, last_mask = None, None, None
    rows = []
    for path in files:
        frame,alpha = image_and_mask(path)
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        # An empty tracker mask is missing evidence. Do not substitute scenery.
        obs = None if alpha is not None and alpha.mean()<.004 else silhouette(frame,alpha)
        box = obs["box"] if obs else last_box
        shift,road,duplicate = None,None,False
        if prev is not None:
            if prev.shape!=gray.shape:
                raise ValueError("原视频分辨率中途发生变化。")
            if box:
                x,y,w,h = box
                diff = cv2.absdiff(prev,gray)[y:y+h,x:x+w]
                duplicate = diff.mean()<.65 and np.percentile(diff,99)<5
                if not duplicate:
                    shift = camera_shift(prev,gray,last_box or box)
                    if last_mask is not None and last_box and obs and obs["mask"]=="SAM":
                        road = ground_shift(prev,gray,last_mask,last_box[1]+last_box[3])
        rows.append(dict(subject=obs,duplicate=bool(duplicate),camera=shift,ground_flow=road))
        prev,last_box,last_mask = gray,box,alpha
    if any(b-a>=max(4,round(.35*fps)) for a,b in ranges(np.array([r["subject"] is None for r in rows]))):
        raise ValueError("检测到连续缺失的主体或转场，请按连续镜头分段捕捉。")
    if sum(r["subject"] is not None for r in rows)<.75*len(rows):
        raise ValueError("主体轮廓不稳定。请在动捕页选择 SAM 主体后重试，或使用逐爪校正。")
    return dict(size=list(gray.shape[::-1]),fps=float(fps),frames=rows)


def fill_missing(a, good):
    if not np.any(good):
        raise ValueError("没有可用的观测帧。")
    flat = a.reshape(len(a),-1)
    for v in flat.T:
        v[~good] = np.interp(np.flatnonzero(~good),np.flatnonzero(good),v[good])
    return a


def body_evidence(obs, body, marks=None):
    rows = obs["frames"]
    n = len(rows)
    if n!=len(body["root"]):
        raise ValueError("原片与骨骼帧数不同，未生成新版本。")
    valid = np.array([r["subject"] is not None for r in rows])
    torso = np.zeros((n,2,2))
    heights = np.zeros(n)
    for i,r in enumerate(rows):
        if valid[i]:
            torso[i] = r["subject"]["torso"]
            heights[i] = r["subject"]["box"][3]
    fill_missing(torso,valid)
    fill_missing(heights,valid)
    # glTF Y up, forward determined from the animated shoulders and hips.
    forward = (body["shoulder"]-body["hip"])[:,[0,2]]
    forward /= np.maximum(np.linalg.norm(forward,axis=1,keepdims=True),1e-6)
    flip = forward[:,0]>0
    torso[flip] = torso[flip,::-1]
    duplicate = np.array([r["duplicate"] for r in rows])
    torso = fill_missing(torso,valid & ~duplicate)
    torso = gaussian_filter1d(torso,.85,axis=0)
    if marks:
        # Review landmarks are in paw_review.frame_at pixels.
        for j in range(2):
            anchors = [(int(f)-1,pts[str(j+1)]) for f,pts in marks.items() if str(j+1) in pts]
            if anchors:
                a,xy = zip(*sorted(anchors))
                err = np.array(xy)*obs["size"][0]/obs["mark_width"]-torso[list(a),j]
                for k in range(2):
                    torso[:,j,k] += np.interp(np.arange(n),a,err[:,k])
    scale = np.percentile(heights,75)/obs["stature"]
    return torso, forward, valid, duplicate, scale



def local_periods(obs,cyclic,period,candidates,curve):
    # Keep the winning period where supported. Extend only when a different,
    # repeated cadence fills a substantial independently observed interval.
    n = len(cyclic)
    track = np.zeros(n,dtype=int)
    if period and cyclic.any():
        track[cyclic] = period
        for quality,lag,a,b in sorted(candidates,reverse=True):
            if .8*period <= lag <= 1.25*period or quality<.79:
                continue
            if b-a<1.6*lag or (track[a:b]==0).sum()<1.25*lag:
                continue
            if b<n and n-b<=lag//2 and np.median(np.linalg.norm(curve[b:]-curve[b-lag:n-lag],axis=1))<.18*obs["stature"]:
                b=n
            if a and a<=lag//2 and np.median(np.linalg.norm(curve[:a]-curve[lag:lag+a],axis=1))<.18*obs["stature"]:
                a=0
            track[a:b] = np.where(track[a:b]>0,track[a:b],lag)
        for a,b in ranges(track==0):
            if a and b<n and track[a-1]!=track[b] and b-a<=min(track[a-1],track[b])//2:
                mid=(a+b)//2
                track[a:mid]=track[a-1]
                track[mid:b]=track[b]
        cyclic[:] = track>0
    obs["period_track"]=track.tolist()


def signed_sections(obs,cyclic,duplicate,travel,low_steps,p,forward,backstroke):
    # Separate runs at contact evidence gaps or cadence transitions.
    n=len(cyclic)
    periods=np.asarray(obs.get("period_track",np.zeros(n)),int)
    signs=np.ones(n)
    if not cyclic.any():
        return signs,backstroke,[]
    good=low_steps & (np.abs(travel)>.025) & (np.abs(travel)<.4)
    votes=np.where(good,np.sign(travel),0)
    sections=[]
    for a,b in ranges(cyclic):
        changes=np.flatnonzero(np.diff(periods[a:b]))+a+1
        for start,end in zip([a,*changes],[*changes,b]):
            lag=int(periods[start])
            window=votes[start:end-1]
            if np.count_nonzero(window)<4 or abs(window.sum())<.30*np.count_nonzero(window):
                raise ValueError("循环片段缺少一致的前进或后退证据，请复核运动方向。")
            signs[start:end]=np.sign(window.sum())
            # If extra exposures repeat the same pose, finite differences
            # consist of zero holds and short spikes. Smooth solely for speed.
            if lag and duplicate[start:end].mean()>.40:
                path=gaussian_filter1d(p[start:end,:,[0,2]],.075*lag,axis=0)
                vel=np.gradient(path,axis=0)
                backstroke[start:end]=-np.einsum("nki,ni->nk",vel,forward[start:end])
            sections.append((start,end))
    # Let approach frames use the local direction, without inventing support
    # or applying a locomotion prior between two separated runs.
    ix=np.flatnonzero(cyclic)
    signs=np.sign(np.interp(np.arange(n),ix,signs[ix]))
    return signs,backstroke,sections


def cadence_speed(along,evidence,sections):
    if not sections:
        return np.zeros(len(along))
    speed=np.zeros(len(along))
    for start,end in sections:
        reliable=along[start:end][evidence[start:end]]
        if reliable.size<3 or np.median(reliable)<=0:
            raise ValueError("循环片段缺少可匹配的蹬地证据。请复核机位和足部标记。")
        speed[start:end]=np.median(reliable)
    ix=np.flatnonzero(speed>0)
    return np.interp(np.arange(len(along)),ix,speed[ix])


def camera_track(obs, duplicates):
    """Select one reference plane for the whole interval, never mix two depths."""
    rows=obs["frames"]
    independent=~duplicates.copy()
    independent[0]=False
    def flow(field,minimum):
        measured=np.array([r.get(field) is not None for r in rows]) & independent
        values=np.array([r.get(field) or [0.,0.] for r in rows],float)
        coverage=float(measured.sum()/max(1,independent.sum()))
        gaps=independent & ~measured
        long_gap=any(b-a>max(3,round(.35*obs["fps"])) for a,b in ranges(gaps[independent]))
        reliable=bool(coverage>=minimum and not long_gap)
        if reliable:
            fill_missing(values,measured)
        values[~independent]=0.
        return values,measured,reliable,coverage
    far,seen,good,bg_coverage=flow("camera",.60)
    nearby,visible,usable,road_coverage=flow("ground_flow",.70)
    # Parallax changes the horizontal pan at walking height. Vertical flow
    # at this depth includes perspective changes along the path.
    road_pan=nearby[visible,0]
    if usable and (np.median(abs(road_pan))>.5 or not good):
        shift=nearby
        shift[:,1]=far[:,1] if good else 0.
        seen,good,plane=visible,True,"地面"
    else:
        shift=far
        plane="背景" if good else "未确认"
    obs["camera_info"]=dict(plane=plane,background_coverage=bg_coverage,
                            ground_coverage=road_coverage,measured=seen.tolist(),
                            interpolated=(independent & ~seen & good).tolist())
    return shift,good


def motion_mode(obs, requested, torso, forward, p, valid, duplicates, scale):
    rows = obs["frames"]
    fps = obs["fps"]
    n = len(rows)
    shift,good_camera = camera_track(obs,duplicates)
    moving = good_camera and np.max(np.linalg.norm(shift.cumsum(0),axis=1)) > .04*scale
    if requested=="跟随机位" and not good_camera:
        raise ValueError("背景纹理不足，无法可靠补偿镜头。请选自动判断或原地循环。")
    use_shift = requested=="跟随机位" or (requested=="自动判断" and moving)
    camera = shift.cumsum(0) if use_shift else np.zeros_like(shift)
    centers = torso.mean(1)-camera
    # Look for recurring motion in the source outline and the local stride.
    # A crouch or a single backwards step is insufficient to establish a gait.
    curve = np.einsum("nki,ni->nk",p[:,:,[0,2]],forward)
    period, best = None, 0.
    candidates=[]
    cyclic = np.zeros(n,dtype=bool)
    width = np.array([r["subject"]["box"][2] if r["subject"] else 0 for r in rows],float)
    fill_missing(width,valid)
    for lag in range(max(4,round(.19*fps)),min(round(1.3*fps)+1,n//2+1)):
        local = np.linalg.norm(curve[lag:]-curve[:-lag],axis=1)
        excursion = np.linalg.norm(curve[lag:]-curve[lag//2:n-lag+lag//2],axis=1)
        visual = np.abs(width[lag:]-width[:-lag])/scale
        match = (local<.145*obs["stature"]) & (visual<.12*obs["stature"])
        match &= excursion>.15*obs["stature"]
        match &= np.linalg.norm(centers[lag:]-centers[:-lag],axis=1)<.19*scale*obs["stature"]
        density = np.convolve(match.astype(float),np.ones(lag)/lag,mode="same")
        active = density>=.69
        for a,b in ranges(active):
            candidates.append((density[a:b].mean(),lag,a,b+lag))
        score = active.sum()/(1+lag/n)
        if active.sum()>=.6*lag and score>best:
            cyclic[:] = False
            for a,b in ranges(active):
                if b-a>=max(2,lag//3):
                    cyclic[a:b+lag] = True
            period,best = lag,score
    if period and cyclic.any():
        # Truncated correlation windows at the ends lose up to half a period.
        end = np.flatnonzero(cyclic)[-1]+1
        if n-end <= period//2 and end>=period and end<n:
            if np.median(np.linalg.norm(curve[end:]-curve[end-period:n-period],axis=1))<.18*obs["stature"]:
                cyclic[end:] = True
    if requested=="原地循环":
        if not cyclic.any():
            cyclic[:] = True
    elif requested!="自动判断" or moving:
        cyclic[:] = False
    local_periods(obs,cyclic,period,candidates,curve)
    if cyclic.any():
        mode = "原地循环"
    elif use_shift:
        mode = "跟随机位"
    else:
        mode = "固定机位" if good_camera or requested=="固定机位" else "弱背景 · 相对运动"
    return mode,camera,cyclic,period,good_camera


def match_feet(obs, torso, scale, p, body, duplicate):
    # A visible contour tip can support only one foot. Unmatched predictions
    # are retained for review with zero observation confidence.
    projected = torso.mean(1)[:,None]+(p-body["trunk"][:,None])[:,:,:2]*[scale,-scale]
    projected[:,:,1] += scale*(.055*obs["stature"]+.18*p[:,:,2])
    xy = projected.copy()
    score = np.zeros(p.shape[:2])
    span = scale*obs["stature"]
    for i,row in enumerate(obs["frames"]):
        if not row["subject"] or not row["subject"]["tips"]:
            continue
        tips = np.asarray(row["subject"]["tips"])
        distance = np.linalg.norm((projected[i,:,None]-tips[None])/[1.,.8],axis=2)/span
        # Dummy columns keep occluded paws from stealing a stronger match.
        cost = np.column_stack((distance,np.full((4,4),.32)))
        for j,k in zip(*linear_sum_assignment(cost)):
            if k<len(tips):
                xy[i,j] = tips[k]
                score[i,j] = np.exp(-.5*(distance[j,k]/.19)**2)
    for j in range(4):
        reliable = score[:,j]>.2
        if reliable.any():
            fill_missing(xy[:,j],reliable)
    for i in np.flatnonzero(duplicate):
        xy[i],score[i] = xy[i-1],score[i-1]
    return xy,score


def flight_evidence(obs, torso, scale, xy, score, camera, valid, duplicate):
    """Return 0=unknown, 1=occluded candidate, 2=clear candidate and extra clearance.

    Coordinates are camera-stabilized and normalized by projected body height.
    A long, slow jump can fool a short moving ground estimate near the apex.
    Require independent lower observations both before and after the candidate,
    a rising trunk, and no detected foot contradicting the airborne hypothesis.
    """
    n = len(xy)
    span = max(float(scale * obs["stature"]), 1.e-6)
    foot = (xy[:, :, 1] - camera[:, 1, None]) / span
    center = (torso[:, :, 1].mean(1) - camera[:, 1]) / span
    seen = (score > .23) & valid[:, None]
    clear = (score > .4) & seen
    distinct = valid & ~duplicate
    width = min(n, max(5, round(1.6 * obs["fps"])))

    def elevation(y, good):
        # Use measured values only. Missing detections and repeated exposures
        # cannot vote for either floor. Require at least two samples per side.
        data = np.where(good & distinct, y, np.inf)

        def past(values):
            pad = np.pad(values, (width, 0), constant_values=np.inf)
            windows = np.lib.stride_tricks.sliding_window_view(pad, width)[:-1]
            count = np.isfinite(windows).sum(1)
            rank = np.maximum(0, np.rint(.85 * (count-1)).astype(int))
            q = np.sort(windows, axis=1)[np.arange(n), rank]
            return np.where(count >= 2, q, -np.inf)

        return np.minimum(past(data), past(data[::-1])[::-1]) - y

    rise = elevation(center, valid)
    lift = np.column_stack([elevation(foot[:, j], seen[:, j]) for j in range(4)])
    count = clear.sum(1)
    high = (count >= 3) & ((lift > .08) | ~seen).all(1)
    candidate = high & (rise > np.where(count == 4, .055, .085))
    # Suppress isolated detector spikes and duplicates of a single exposure.
    edges = np.diff(np.r_[False, candidate, False].astype(int))
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if distinct[a:b].sum() < 2:
            candidate[a:b] = False
    flight = np.where(candidate, np.where(count == 4, 2, 1), 0).astype(np.int8)
    extra = np.where(candidate[:, None] & seen, lift * obs["stature"], 0.)
    return flight, extra


def road_stance(obs, xy, p, torso, camera, ground, low, distinct, score, scale):
    """A short stance can lie between two observed frames at low FPS.

    Require motion with the road in the original image and a compatible
    backstroke on the same limb. A missing observation cannot start a lock.
    """
    plant = np.zeros_like(ground)
    seen = np.flatnonzero(distinct)
    span = scale*obs["stature"]
    center = torso.mean(1)[:,0]
    for a,b in zip(seen[:-1],seen[1:]):
        if b-a>max(3,.12*obs["fps"]):
            continue
        road = camera[b]-camera[a]
        stride = road[0]-(center[b]-center[a])
        if abs(stride)<span*.025:
            continue
        # A foot moving with the sidewalk can shift a few pixels at toe-off.
        err = np.abs(xy[b]-xy[a]-road)
        planted = (ground[a]&ground[b]&low[a]&low[b] &
                   (np.minimum(score[a],score[b])>.30) &
                   (err[:,0]<.025*span+.16*abs(stride)) & (err[:,1]<.05*span))
        retreat = (p[b,:,0]-p[a,:,0])*np.sign(stride)
        planted &= retreat>.008*obs["stature"]
        plant[a:b+1] |= planted
    return plant


def classify(obs, p, h, torso, forward, scale, xy, score, camera, cyclic, valid, duplicate, flight_clearance=None):
    fps = obs["fps"]
    size = obs["stature"]
    # Duplicate exposures carry time but no independent evidence of a stationary foot.
    stable = (xy-camera[:,None])/scale
    distinct = valid & ~duplicate
    seen = (score>.23) & valid[:,None]
    floor = np.zeros_like(h)
    window = max(5,round(.8*fps))
    for j in range(4):
        curve = stable[:,j,1].copy()
        if seen[:,j].any():
            fill_missing(curve,seen[:,j])
        floor[:,j] = percentile_filter(curve,90,size=window,mode="nearest")
    if obs.get("manual_ground"):
        (x1,y1),(x2,y2) = obs["manual_ground"]
        w,height = obs["size"]
        floor = ((y1+(xy[:,:,0]/w-x1)*(y2-y1)/(x2-x1))*height-camera[:,None,1])/scale
    clearance = floor-stable[:,:,1]
    if flight_clearance is None:
        _,flight_clearance = flight_evidence(obs,torso,scale,xy,score,camera,valid,duplicate)
    clearance = np.maximum(clearance,flight_clearance)
    span = size*scale
    ground = (clearance < .063*size) & seen
    speed = np.zeros_like(h)
    for j in range(4):
        samples = distinct & seen[:,j]
        if samples.sum()<2:
            speed[:,j] = np.inf
            continue
        track = fill_missing(stable[:,j].copy(),samples)
        speed[:,j] = np.linalg.norm(np.gradient(track,axis=0),axis=1)*fps/size
        # A jump out and back has zero central derivative. It cannot by
        # itself supply two independent observations of a stationary paw.
        adjacent = np.linalg.norm(np.diff(track,axis=0),axis=1)*fps/size
        speed[1:-1,j] = np.maximum(speed[1:-1,j],.55*np.minimum(adjacent[:-1],adjacent[1:]))
    relative = h-h.min(1,keepdims=True)
    projected_speed = np.gradient(p[:,:,[0,2]],axis=0)
    backstroke = -np.einsum("nki,ni->nk",projected_speed,forward)
    # On a loop, measure the signed speed of the visible low paws relative
    # to the body. Their screen travel is opposite the desired body travel.
    relative_x = (xy[:,:,0]-torso.mean(1)[:,None,0])/span
    low_steps = ground[1:] & ground[:-1] & ~duplicate[1:,None] & cyclic[1:,None]
    travel = -np.diff(relative_x,axis=0)*np.sign(forward[1:,0,None])
    signs,backstroke,sections = signed_sections(obs,cyclic,duplicate,travel,low_steps,p,forward,backstroke)
    along = signs[:,None]*backstroke
    low = relative < .13*size
    active = (along>.28*size/fps) & cyclic[:,None] & low
    # A visible paw sweeping forward in the source can veto a mistaken low
    # stance even if the pose model itself missed part of the swing.
    sweep = np.zeros_like(ground)
    for j in range(4):
        idx = np.flatnonzero(distinct & (score[:,j]>.45) & (np.abs(forward[:,0])>.35))
        if len(idx)<3:
            continue
        left, mid, right = idx[:-2], idx[1:-1], idx[2:]
        direction = signs[mid]*np.sign(forward[mid,0])
        distance = direction*(relative_x[right,j]-relative_x[left,j])
        rate = distance*fps/(right-left)
        visible = (right-left<=max(4,round(.18*fps))) & (rate>1.) & (rate<8.)
        sweep[mid,j] = visible & (cyclic[mid] | (speed[mid,j]>.8))
    for i in np.flatnonzero(duplicate):
        sweep[i] = sweep[i-1]
    evidence = active & ground & ~sweep & distinct[:,None]
    stride = cadence_speed(along,evidence,sections)
    # Screen evidence vetoes a low 3-D paw which is visibly lifted.
    air = (seen & (clearance>.08*size)) | (relative>.16*size) | sweep
    quiet = ground & (speed<.44) & (relative<.125*size)
    if obs.get("camera_info",{}).get("plane")=="地面" and np.any(camera):
        # For 2-frame stances the centred derivative includes the preceding
        # swing or the following lift. Check the pair on its own as well.
        quiet |= road_stance(obs,xy,p,torso,camera,ground,low,distinct,score,scale)
    rolling = ground & (along>stride[:,None]*.10) & low
    planted = np.where(cyclic[:,None],rolling,quiet) & ~air
    if cyclic.any():
        # A fast transition can precede the first full repeated stride.
        start = np.flatnonzero(cyclic)[0]
        approach = np.arange(len(h))<start
        approach &= np.arange(len(h))>=start-(int(fps*.5))
        planted |= approach[:,None] & rolling & ~air
    # Repeated exposures cannot open a new independent support interval.
    for j in range(4):
        for a,b in ranges(planted[:,j]):
            if b-a<2 or np.count_nonzero(distinct[a:b])<2:
                planted[a:b,j] = False
    swing = air | (cyclic[:,None] & (along<-.25*size/fps))
    sliding = ground & ~swing & ~planted & ~cyclic[:,None] & (speed<1.3)
    states = np.select([planted,sliding,swing],[2,1,0],default=-1)
    # Phase names describe the measured transition, never infer flight solely
    # from an empty support mask.
    phase = np.full(states.shape,"待核",dtype=object)
    phase[states==1] = "滑动接触"
    phase[states==0] = "摆动"
    phase[states==2] = "支撑"
    for j in range(4):
        for a,b in ranges(planted[:,j]):
            if a and seen[a,j]:
                phase[a,j] = "落地"
            if b<len(h) and cyclic[b-1] and along[b-1,j]>0:
                phase[b-1,j] = "蹬地"
    signed=signs*stride
    return states,phase,float(signed[0]) if np.ptp(signed)==0 else signed,clearance,sweep


def global_root(p,h,body,torso,scale,forward,camera,cyclic,stride,states,score,valid,duplicate,fps,centroid,flight=None,stature=None,rapid=False):
    n = len(h)
    mask = states==2
    if not np.any(mask[1:] & mask[:-1]):
        raise ValueError("没有可验证的连续支撑段，请用逐爪校正复核。")
    identity = sparse.eye(n,format="csr")
    change = identity[1:]-identity[:-1]
    accel = change[1:]-change[:-1]
    # Long quiet stances also constrain accumulated drift, not only speed.
    first, last, displacement = [], [], []
    stance_edges = []
    for j in range(4):
        for a,b in ranges(mask[:,j] & ~cyclic):
            if b-a>1:
                stance_edges.append((a,b-1,j))
            if b-a>=4:
                first.extend([a]*(b-a-1))
                last.extend(range(a+1,b))
                displacement.extend(p[a,j]-p[a+1:b,j])
    # Each stance contributes a constant-foot velocity constraint.
    weights = np.minimum(score[1:],score[:-1])*(mask[1:] & mask[:-1])
    weights *= np.where(duplicate[1:,None],.45,1.)
    weight = weights.sum(1)
    foot_speed = -np.einsum("ij,ijk->ik",weights,np.diff(p,axis=0))/np.maximum(weight[:,None],1e-8)
    speed = np.zeros((n-1,3))
    speed[:,[0,2]] = forward[:-1]*(stride if np.ndim(stride)==0 else np.asarray(stride[:-1])[:,None])
    loop = cyclic[1:] & cyclic[:-1]
    # Include a soft visual guide in the fixed frame. On a treadmill its
    # horizontal displacement is unobservable, so use a velocity prior instead.
    center = torso.mean(1)-camera
    observed = (center-center[0])*[1,-1]/scale
    local = body["trunk"]-body["trunk"][0]
    guide = observed-local[:,:2]
    # Image area is not mass. Use its motion only as a weak, separate cue
    # for the body proxy, with no absolute depth or mass assumption.
    area_motion = centroid-camera
    area_motion = (area_motion-area_motion[0])*[1,-1]/scale
    mass_guide = area_motion - (body["com"]-body["com"][0])[:,:2]
    following = np.ptp(camera[:,0]) > .2*scale
    grounded = mask.any(1)
    # Avoid asking a shorter contact chain to extend beyond its reach.
    height = -np.where(mask,h,-np.inf).max(1)
    height[~grounded] = 0
    guide[:,1] -= np.median((guide[:,1]-height)[grounded])
    visual = valid*np.where(duplicate,.4,1.)
    # In a stationary exercise, almost identical start/end image silhouettes
    # and local poses give a useful boundary condition on unobserved depth.
    static_view = not cyclic.any() and np.max(np.linalg.norm(observed,axis=1))<.4
    returns = (np.linalg.norm(observed[-1])<.055 and
               np.linalg.norm(p[-1]-p[0],axis=1).mean()<.065)
    delta = np.zeros((n,3))
    for axis in range(3):
        mats,targets = [],[]

        def constrain(mat,values,w):
            mats.append(mat.multiply(np.asarray(w).reshape(-1,1)))
            targets.append(values*w)

        # Smooth acceleration of the estimated mass center, not just the root.
        regularity = (3.6 if axis==1 else 1.2)*(fps/30)**1.5
        if following and axis!=1:
            regularity = max(regularity,3.5 if rapid else 1.55)
        height_gain, ground_gain = .66, 1.5
        if axis == 1 and flight is not None and np.any(flight):
            airborne = (flight>0) & ~(states>0).any(1)
            active = airborne[:-2] | airborne[1:-1] | airborne[2:]
            regularity *= np.where(active,.23,1.)
            height_gain = np.where(airborne,np.where(flight==2,2.3,1.5),.66)
            near = np.convolve(np.pad(airborne,3),np.ones(7),"valid") > 0
            ground_gain = np.where(near,4.,1.5)
        constrain(accel,-(accel@body["com"][:,axis]),regularity)
        if axis==1:
            constrain(identity,height,ground_gain*grounded)
            constrain(identity,guide[:,1],height_gain*visual)
            constrain(change,np.diff(mass_guide[:,1]),.28*np.minimum(visual[:-1],visual[1:]))
        else:
            constrain(identity[:1],np.zeros(1),5.)
            if first:
                constrain(identity[last]-identity[first],np.array(displacement)[:,axis],.28)
            constrain(change,foot_speed[:,axis],np.sqrt(weight)*(.8 if rapid else 1.))
            constrain(change,speed[:,axis],1.35*loop.astype(float))
            constrain(change,np.zeros(n-1),.12*(~loop))
            if static_view and returns:
                constrain(identity[-1:]-identity[:1],np.zeros(1),2.)
            if static_view and axis==2:
                constrain(identity,np.zeros(n),.11)
            if following and axis==2:
                # Single-view lateral tracking does not observe depth. Weakly
                # align the velocity with the rig only for side-on poses.
                fx,fz = forward[:-1].T
                lateral = np.abs(fx)>.88
                projected = np.diff(guide[:,0])*fz/np.where(lateral,fx,1.)
                constrain(change,projected,.54*lateral)
            if axis==0:
                # Segment-local differences avoid snapping back to zero after a loop.
                constrain(change,np.diff(guide[:,0]),.65*(~loop)*np.minimum(visual[:-1],visual[1:]))
                constrain(change,np.diff(mass_guide[:,0]),.25*(~loop)*np.minimum(visual[:-1],visual[1:]))
                before = np.cumsum(cyclic)==0
                guide_weight = (.48 if cyclic.any() else .36 if rapid else .23 if following else .13)*visual*before
                if cyclic.any():
                    onset = np.flatnonzero(cyclic)[0]
                    guide_weight[onset] = visual[onset]
                constrain(identity,guide[:,0],guide_weight)
        system = sparse.vstack(mats,format="csr")
        fit = lsqr(system,np.concatenate(targets),atol=1e-9,btol=1e-9,iter_lim=10*n)
        if following and axis==0 and stature and stance_edges:
            # An overlong stride would exceed the bounded IK correction.
            # Add soft limits only to stances whose end points disagree.
            starts,ends,paws = np.array(stance_edges).T
            raw = p[ends,paws,0]-p[starts,paws,0]
            drift = raw+fit[0][ends]-fit[0][starts]
            limit = .18*stature
            over = abs(drift)>limit
            if over.any():
                target = np.sign(drift[over])*limit-raw[over]
                constrain(identity[ends[over]]-identity[starts[over]],target,2.2 if rapid else 1.7)
                fit = lsqr(sparse.vstack(mats,format="csr"),np.concatenate(targets),
                           atol=1e-9,btol=1e-9,iter_lim=10*n)
        if fit[1] not in (0,1,2,4,5) or not np.isfinite(fit[0]).all():
            raise ValueError("联合求解未收敛，请复核原片与支撑区间。")
        delta[:,axis] = fit[0]
    delta[:,[0,2]] -= delta[:1,[0,2]]
    if following and stature and stance_edges and not cyclic.any():
        refine_tracking_inertia(delta,body["com"],identity,accel,stance_edges,forward,
                                valid & ~duplicate,flight,stature,fps)
        if rapid:
            coupled_contact_motion(delta,body["com"],p,mask,score,guide[:,0],
                                   identity,accel,stance_edges,forward,valid,duplicate,
                                   flight,stature,fps)
    return delta


def estimate(bvh, obs, requested, marks=None, corrections=None):
    if requested not in MODES[:-1]:
        raise ValueError("请选择有效的运动解析方式。")
    mesh = bvh.with_name("Dog_mesh.glb")
    body = skeleton(mesh)
    p,h,size = sole_tracks(GLTF2().load(str(mesh)),DEFAULT_FEET)
    obs["stature"] = size
    torso,forward,valid,duplicate,scale = body_evidence(obs,body,marks)
    centroid = np.array([r["subject"].get("centroid",torso[i].mean(0)) if r["subject"] else [0,0]
                         for i,r in enumerate(obs["frames"])],float)
    fill_missing(centroid,valid & ~duplicate)
    mode,camera,cyclic,period,good = motion_mode(obs,requested,torso,forward,p,valid,duplicate,scale)
    xy,score = match_feet(obs,torso,scale,p,body,duplicate)
    if mode=="跟随机位":
        camera = foot_plane(obs,camera,xy,score,p,h,valid,duplicate,scale,forward)
    rapid = mode=="跟随机位" and running_view(obs,torso,camera,valid,duplicate,scale,forward)
    if rapid:
        camera = exposure_camera(obs,camera,valid,duplicate)
        xy,score = temporal_paws(obs,torso,scale,p,body,duplicate,score)
    flight,extra = flight_evidence(obs,torso,scale,xy,score,camera,valid,duplicate)
    states,phase,stride,clearance,sweep = classify(obs,p,h,torso,forward,scale,xy,score,camera,
                                           cyclic,valid,duplicate,extra)
    candidates = np.zeros_like(states,bool)
    if rapid:
        candidates = timed_contact(obs,xy,score,torso,p,h,scale,camera,valid,duplicate,clearance,sweep,flight)
        locks = reachable_window(candidates,obs,p,body,torso,scale,camera,score,duplicate)
        states[(states==2) & ~locks] = -1
        states[candidates & ~locks] = 1
        states[locks] = 2
        phase[:] = np.array(["待核","摆动","滑动接触","支撑"])[states+1]
        phase[candidates & ~locks] = "候选接触"
        for j in range(4):
            for a,b in ranges(locks[:,j]):
                if a:
                    phase[a,j] = "踩稳"
    auto_locks = states==2
    solve_weight = score.copy()
    if corrections is not None:
        revised = edited(corrections,len(p))
        changed = revised!=np.maximum(states,0)
        states[changed] = revised[changed]
        phase[changed] = np.array(["解除","滑动接触","支撑"])[states[changed]]
        solve_weight[changed & (states==2)] = 1.
    delta = global_root(p,h,body,torso,scale,forward,camera,cyclic,stride,states,solve_weight,
                        valid,duplicate,obs["fps"],centroid,flight,size,rapid=rapid)
    return dict(mode=mode,period=period,cyclic=cyclic,torso=torso,forward=forward,
                camera=camera,camera_ok=bool(good),scale=scale,valid=valid,duplicate=duplicate,
                xy=xy,score=score,states=states,phase=phase,stride=stride,clearance=clearance,
                timing_active=rapid,contact_candidates=candidates,auto_locks=auto_locks,
                root_delta=delta,reviewed=corrections is not None,solve_weight=solve_weight,
                visible_swing=sweep,centroid=centroid,flight=flight)


def evaluate(d, obs, mesh, calibration=None):
    final = skeleton(mesh)
    fps = obs["fps"]
    xy = d["torso"]
    scale = d["scale"]
    n = len(xy)
    # Weak perspective, first-frame registration only. For an in-place loop,
    # remove constant locomotion from the render camera, not the local bob.
    offset = np.zeros((n,2))
    prior = np.broadcast_to(d["stride"],(n,))
    for start,end in ranges(d["cyclic"]):
        changes = np.flatnonzero(np.diff(prior[start:end]))+start+1
        for a,b in zip([start,*changes],[*changes,end]):
            left = a if a==start else a-1
            if b-left>1:
                travel = final["root"][b-1,0]-final["root"][left,0]
                offset[left:b,0] += np.linspace(0,travel,b-left)
                offset[b:,0] += travel
    predicted = np.stack((final["shoulder"],final["hip"]),axis=1)[:,:,:2]
    projected = (predicted-predicted[0]-offset[:,None])*[scale,-scale]+xy[0]+d["camera"][:,None]
    residual = np.linalg.norm(projected-xy,axis=2)
    good = d["valid"] & ~d["duplicate"]
    signed = np.r_[0,(np.diff(final["root"][:,[0,2]],axis=0)*d["forward"][:-1]).sum(1)]
    velocity = np.gradient(final["com"],axis=0)*fps
    acceleration = np.gradient(velocity,axis=0)*fps
    feet,heights,_ = sole_tracks(GLTF2().load(str(mesh)),DEFAULT_FEET)
    movement = np.linalg.norm(np.diff(feet[:,:,[0,2]],axis=0),axis=2)
    support = d["states"]==2
    pinned = support[:-1] & support[1:]
    # Express the source tracks in screen, torso-relative and camera-stabilized coordinates.
    d.update(final=final,reprojected=projected,screen_error=residual,
             camera_travel_x=offset[:,0],signed_step=signed,com_velocity=velocity,
             com_acceleration=acceleration,feet_world=feet,sole_height=heights,
             relative_xy=d["xy"]-xy.mean(1)[:,None],stabilized_xy=d["xy"]-d["camera"][:,None],
             rmse=float(np.sqrt(np.mean(residual[good]**2))),
             slip=float(movement[pinned].mean()),contact_pairs=int(pinned.sum()),
             max_support_height=float(heights[support].max()))
    confidence = np.max(d["score"],axis=1)
    d["phase_body"] = np.full(n,"接触待核",dtype=object)
    d["phase_body"][support.any(1)] = "支撑"
    free = (d["states"]<=0).all(1)
    d["phase_body"][free & (d["flight"]==2)] = "可能腾空"
    d["phase_body"][free & (d["flight"]==1)] = "疑似腾空（遮挡）"
    d["phase_body"][support.any(1) & (velocity[:,1]<-.1*obs["stature"])] = "下压"
    d["phase_body"][support.any(1) & (velocity[:,1]>.1*obs["stature"])] = "上升"
    d["phase_body"][((d["phase"]=="落地").any(1)) & (confidence>.4)] = "落地"
    gait_metrics(d,obs,PAWS,calibration)


def summary(d, obs):
    n = len(d["signed_step"])
    cycle = d["cyclic"]
    quality = "背景纹理不足，镜头运动待核。" if not d["camera_ok"] else ""
    text = [f'{n} 帧 · {obs["fps"]:.3g} FPS · {d["mode"]} · 近重复 {d["duplicate"].sum()} 帧。{quality}']
    if obs.get("clip"):
        clip = obs["clip"]
        text.append(f'对应原记录第 {clip["source_first"]}–{clip["source_last"]} 帧，以下均为片段内帧号。')
    info = obs["camera_info"]
    if d["mode"]=="跟随机位":
        text.append(f'水平补偿参考{info["plane"]}。可用观测覆盖率（不含重复帧）'
                    f' 地面 {info["ground_coverage"]:.1%}，背景 {info["background_coverage"]:.1%}。')
        if any(info["interpolated"]):
            text.append("镜头位移估补帧　"+summary_ranges(info["interpolated"]))
        if info.get("foot_gain",1.)!=1.:
            track = info.get("foot_gain_track")
            gain = f'{min(track):.3f}–{max(track):.3f}' if track else f'{info["foot_gain"]:.3f}'
            text.append(f'脚边视差修正系数 {gain}，依据 {info["gain_paws"]} 只脚的低位后蹬画面。')
    if cycle.any():
        lags = sorted(set(obs.get("period_track",[]))-{0})
        period = "局部周期约 "+" / ".join(map(str,lags))+" 帧" if lags else "按手动模式处理"
        text.append(f"第 {summary_ranges(cycle)} 帧采用循环步态，{period}。行进距离由步幅估算。")
    air = np.isin(d["phase_body"],["可能腾空","疑似腾空（遮挡）"])
    if air.any():
        text.append("腾空候选帧（含部分遮挡）　"+summary_ranges(air))
    if d.get("timing_active"):
        seen = d["valid"] & ~d["duplicate"]
        hits = (d["states"]==2).any(1) & seen
        nwin = sum(len(list(ranges(col))) for col in d["contact_candidates"].T)
        text.append(f'快跑逐足核验发现 {nwin} 段接触候选，独立画面中 {hits.sum()}/{seen.sum()} 帧有踩稳足。'
                    '候选接触只约束高度。原片区间和最终锁定见 contact_windows.csv。')
    convention = "，循环段分段扣除匀速行进" if cycle.any() else ""
    text += [f'沿身体朝向累计 {d["signed_step"].sum():+.3f} 模型单位，支撑足滑 {d["slip"]:.4g} 单位/帧。',
             f'肩髋回投影 RMS {d["rmse"]:.1f} 像素（宽 {obs["size"][0]}，首帧对齐{convention}）。',
             f'有踩稳标记 {(d["states"]==2).any(1).sum()}/{n} 帧。覆盖率仅描述判定范围。',
             f'踩稳时脚底最大离地高度 {d["max_support_height"]:.4f} 模型单位。未判稳支撑的帧　'+summary_ranges(~(d["states"]==2).any(1)),
             "质心由分段权重估算。足滑仅统计同一足连续踩稳的区间。"]
    reliable = np.isin(d["support_status"],["静态投影","动态近似"])
    text.append(f'支撑比例可参考 {reliable.sum()} 帧，待核 {(d["support_valid"] & ~reliable).sum()} 帧，'
                f'无解 {(~d["support_valid"]).sum()} 帧。仅在确认踩稳的足间分配，非测力结果。')
    m = d["metric"]
    if m:
        text.append(f'按第 {m["first"]}–{m["last"]} 帧实测水平净位移 {m["meters"]:.3f} 米标定，'
                    f'每模型单位 {m["meters_per_unit"]:.4f} 米。动态近似 {d["support_dynamic"].sum()} 帧，'
                    '其余有解帧按静态投影。动画文件保持原模型比例。')
    else:
        text.append("未标定实地距离，支撑比例按静态投影估算，快跑时请重点复核。")
    lengths = [r["stride"] for r in d["strides"] if r["included"]]
    skipped = len(d["strides"])-len(lengths)
    if lengths:
        med = np.median(lengths)
        unit = f'约 {med*m["meters_per_unit"]:.3f} 米' if m else f'{med:.3f} 模型单位'
        text.append(f'同足跨步候选 {len(lengths)} 次，跨步长中位数 {unit}。见动作包 strides.csv。')
    else:
        text.append("未观察到可配对的同足跨步。")
    if skipped:
        text.append(f'另有 {skipped} 段短移或周期异常，保留待核，不计入中位数。')
    return "\n".join(text)


def make_preview(ctx, obs, d, filename):
    n = len(d["states"])
    axis = np.linspace(185,1245,n)
    base = Image.new("RGB",(1280,720),"#0d1726")
    text = ImageDraw.Draw(base)
    def label(x,y,s,color=WHITE,size=17):
        text.text((x,y),s,font=FONTS[size],fill=color)
    label(26,14,"原视频运动解析",WHITE,24)
    label(235,22,d["mode"],GREEN)
    info = obs["camera_info"]
    tracking = d["mode"]=="跟随机位"
    if tracking:
        label(420,22,"水平补偿参考"+info["plane"],MUTED)
    label(700,63,"四足接触  /  支撑占比估计",WHITE,20)
    label(700,240,"绿点  画面观测   /   金圈  肩髋回投影",GREEN)
    label(700,279,f'肩髋平均回投影误差（RMS）  {d["rmse"]:.1f} px',MUTED)
    if tracking:
        hint = f'观测覆盖    地面 {info["ground_coverage"]:.1%}    背景 {info["background_coverage"]:.1%}    已排除重复帧'
    elif d["cyclic"].any():
        hint = "循环段按步幅估算行程，回投影分段扣除匀速行进"
    else:
        hint = "位移以模型单位计，脚下无支撑标记的帧仍需复核"
    label(700,314,hint,MUTED,15)
    label(700,347,"白十字为轮廓面积中心，灰色为待核。仅显示可见匹配点",MUTED,15)
    label(26,475,"沿朝向累计",BLUE)
    label(26,581,"近似质心高度",GOLD)
    label(26,681,"模型单位   /   高度相对首帧   /   红底为沿身体朝向反向移动的区间   /   支撑判断与镜头补偿均可复核",MUTED,15)
    curves = [d["signed_step"].cumsum(),d["final"]["com"][:,1]-d["final"]["com"][0,1]]
    for k,v in enumerate(curves):
        y = 466+k*105
        text.rectangle((185,y,1245,y+82),fill="#19293b")
        if k==0:
            for a,b in ranges(d["signed_step"]<0):
                text.rectangle((axis[a],y,axis[b-1]+1,y+82),fill="#59343b")
        ytrack = y+74-67*(v-v.min())/max(.0001,np.ptp(v))
        text.line(list(zip(axis,ytrack)),fill=[BLUE,GOLD][k],width=3)
    stream = imageio_ffmpeg.write_frames(str(filename),(1280,720),fps=obs["fps"],
                                        codec="libx264",quality=8,output_params=["-movflags","+faststart"])
    stream.send(None)
    try:
        for i in range(n):
            image = base.copy()
            text = ImageDraw.Draw(image)
            frame = Image.fromarray(cv2.cvtColor(frame_at(ctx,i+1),cv2.COLOR_BGR2RGB))
            ratio = min(640/frame.width,384/frame.height)
            frame = frame.resize((round(frame.width*ratio),round(frame.height*ratio)))
            image.paste(frame,(24,60))
            factor = frame.width/obs["size"][0]
            def marker(pt,color,outline=False):
                x,y = pt*factor+[24,60]
                if 24<=x<=24+frame.width and 60<=y<=60+frame.height:
                    radius = 8 if outline else 5
                    text.ellipse((x-radius,y-radius,x+radius,y+radius),fill=None if outline else color,
                                 outline=color if outline else "#132337",width=2)
            if d["valid"][i]:
                x,y = d["centroid"][i]*factor+[24,60]
                text.line((x-6,y,x+6,y),fill=WHITE,width=2)
                text.line((x,y-6,x,y+6),fill=WHITE,width=2)
                for pt in d["torso"][i]:
                    marker(pt,GREEN)
                for pt in d["reprojected"][i]:
                    marker(pt,GOLD,True)
            for j,name in enumerate(PAWS):
                state = d["states"][i,j]
                color = {2:GREEN,1:GOLD,0:BLUE,-1:MUTED}[state]
                if d["score"][i,j]>.23:
                    marker(d["xy"][i,j],color)
                x,y = 700+(j%2)*250,106+(j//2)*47
                label(x,y,name,MUTED)
                label(x+62,y,d["phase"][i,j],color,20)
                if d["support_valid"][i] and state==2:
                    trusted = d["support_status"][i] in ("静态投影","动态近似")
                    label(x+166,y+2,f'{d["support_share"][i,j]:.0%}',GREEN if trusted else MUTED)
            label(1025,65,d["support_status"][i],GOLD)
            label(705,194,d["phase_body"][i],WHITE,20)
            if d["duplicate"][i]:
                label(920,194,"近重复帧",GOLD)
            elif tracking and info["interpolated"][i]:
                label(920,194,"镜头位移估补",GOLD)
            if obs.get("clip"):
                label(775,20,f'原记录第 {obs["clip"]["source_first"]+i} 帧',MUTED)
            label(1040,16,f"第 {i+1:03} 帧  /  {n}",WHITE,20)
            label(700,385,f'当前帧   Root 前进量  {d["signed_step"][i]:+.4f}',WHITE)
            if d["timing_active"]:
                names = "  ".join(name for name,hit in zip(PAWS,d["contact_candidates"][i]) if hit)
                label(700,414,"接触候选   "+(names or "无"),GOLD)
            for k,v in enumerate(curves):
                y = 466+k*105
                text.line((axis[i],y,axis[i],y+82),fill=WHITE,width=2)
                label(26,y+40,f"{v[i]:+.4f}",WHITE,20)
            stream.send(image.tobytes())
    finally:
        stream.close()


def write_tracks(path, d, obs):
    fps = obs["fps"]
    info = obs["camera_info"]
    headers = ["帧","时间秒","有效轮廓","近重复","循环段","轮廓中心X像素","轮廓中心Y像素","沿朝向位移增量","躯干阶段"]
    tracks = {"Root":d["final"]["root"],"躯干":d["final"]["trunk"],"近似质心":d["final"]["com"],
              "质心速度":d["com_velocity"],"质心加速度":d["com_acceleration"]}
    headers.extend(name+axis for name in tracks for axis in "XYZ")
    headers.extend(name+field for name in PAWS for field in ("阶段","匹配度","画面前摆","足底高度"))
    headers.extend(["原记录帧","水平补偿参考","镜头位移估补","累计镜头X像素","累计镜头Y像素",
                    "地面水平增量像素","背景水平增量像素","局部周期帧","循环步幅每帧","腾空证据级别"])
    headers.extend(["脚边视差修正系数","支撑估计状态","支撑诊断分","投影偏差模型单位","使用加速度修正"])
    headers.extend(name+"支撑比例估计" for name in PAWS)
    headers.extend(["每模型单位米数","沿朝向位移增量米","质心相对首帧X米","质心相对首帧Y米","质心相对首帧Z米"])
    headers.extend(name+field for name in PAWS for field in ("接触候选","自动锁定","最终锁定"))
    m = d["metric"]
    prior = np.broadcast_to(d["stride"],(len(d["states"]),))
    gains = info.get("foot_gain_track") or [info.get("foot_gain",1.)]*len(prior)
    with path.open("w",encoding="utf-8-sig",newline="") as out:
        writer = csv.writer(out)
        writer.writerow(headers)
        for i,step in enumerate(d["signed_step"]):
            row = [i+1,i/fps,int(d["valid"][i]),int(d["duplicate"][i]),int(d["cyclic"][i]),
                   *d["centroid"][i],step,d["phase_body"][i]]
            for values in tracks.values():
                row.extend(values[i])
            for j in range(4):
                row.extend([d["phase"][i,j],d["score"][i,j],int(d["visible_swing"][i,j]),d["sole_height"][i,j]])
            frame = obs["frames"][i]
            tracking = d["mode"]=="跟随机位"
            row.extend([obs.get("clip",{}).get("source_first",1)+i,info["plane"] if tracking else "未启用",
                        int(tracking and info["interpolated"][i]),*d["camera"][i],
                        (frame.get("ground_flow") or [""])[0],(frame.get("camera") or [""])[0],
                        obs["period_track"][i],prior[i] if d["cyclic"][i] else "",int(d["flight"][i])])
            row.extend([gains[i],d["support_status"][i],d["support_quality"][i],
                        d["support_error"][i],int(d["support_dynamic"][i])])
            row.extend(d["support_share"][i] if d["support_valid"][i] else [""]*4)
            if m:
                factor = m["meters_per_unit"]
                row.extend([factor,step*factor,*((d["final"]["com"][i]-d["final"]["com"][0])*factor)])
            else:
                row.extend([""]*5)
            for j in range(4):
                row.extend([int(d["contact_candidates"][i,j]) if d["timing_active"] else "",
                            int(d["auto_locks"][i,j]),int(d["states"][i,j]==2)])
            writer.writerow(row)


def write_result(bvh, ctx, obs, mode, corrections=None, destination=None, calibration=None, studio=None):
    parent = bvh.parents[4]
    timing = parent/"paw_timing.json"
    if timing.is_file():
        details = json.loads(timing.read_text(encoding="utf-8"))
        if all(k in details for k in ("source_run","source_first","source_last")):
            obs["clip"] = details
    marks_file = parent/"body_landmarks.json"
    marks = None
    if marks_file.is_file():
        marks = json.loads(marks_file.read_text(encoding="utf-8"))
        obs["mark_width"] = frame_at(ctx,1).shape[1]
    if studio is not None:
        obs["manual_ground"]=studio.get("ground")
    d = estimate(bvh,obs,mode,marks,corrections)
    if destination is None:
        destination = parent/("root_source_"+uuid.uuid4().hex[:12])
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp)/"ready"
        stage.mkdir()
        mesh,archive,_ = export_root(bvh,stage,multi=True,states=d["states"],
                                                  fps=obs["fps"],root_hint=d["root_delta"])
        evaluate(d,obs,mesh,calibration)
        if studio is not None:
            from studio_solver import refine
            refined=refine(bvh,ctx,obs,d,mesh,stage,studio)
            if refined:
                mesh,archive,_=refined
                evaluate(d,obs,mesh,calibration)
        note = summary(d,obs)
        preview = stage/"source_review.mp4"
        make_preview(ctx,obs,d,preview)
        tracks = stage/"source_tracks.csv"
        write_tracks(tracks,d,obs)
        strides_path = stage/"strides.csv"
        write_strides(strides_path,d)
        windows = stage/"contact_windows.csv"
        write_windows(windows,d,obs,PAWS)
        metadata = dict(version=5,source=ctx["run"],frame_base=1,requested_mode=mode,
                        support_note="仅在踩稳足之间估计比例。support_valid 为假时无解。诊断分不是概率。标定后仅在连续有效帧内近似补偿加速度，未计角动量。",
                        coordinates="glTF XYZ, Y up, model units; image pixels from top left",
                        paws=PAWS,states_legend={"-1":"待核","0":"摆动","1":"滑动或候选接触","2":"踩稳"},
                        mass_percent=WEIGHTS,summary=note,observations=obs,
                        flight_legend={"0":"无充分证据","1":"部分遮挡候选","2":"四足可见候选"},
                        body_anchors=marks,result=d)
        if studio is not None:
            metadata["studio"]=studio
        data = stage/"source_motion.json"
        data.write_text(json.dumps(metadata,default=lambda x:x.tolist(),ensure_ascii=False,
                                   allow_nan=False,separators=(",",":")),encoding="utf-8")
        with zipfile.ZipFile(archive,"a",zipfile.ZIP_DEFLATED) as z:
            z.write(data,data.name)
            z.write(tracks,tracks.name)
            z.write(strides_path,strides_path.name)
            z.write(windows,windows.name)
            z.write(preview,preview.name)
            z.writestr("summary.txt",note)
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError("动作包校验失败。")
        stage.rename(destination)
    return destination,note,edit_rows(d["states"])


def saved_analysis(key,mode,fps=None,corrections=None,source_id=None,calibration=None):
    if not key or not key.startswith("Dog ·") or mode not in MODES[:-1]:
        raise ValueError("请先选择 Dog 动作和解析模式。")
    bvh = available_runs().get(key)
    if not bvh:
        raise ValueError("请刷新动作列表。")
    try:
        ctx = load_context(key)
    except ValueError as exc:
        if "未逐帧对应" in str(exc):
            raise ValueError("抽帧与骨架长度不同。请将原片按连续镜头切分后重新动捕，避免跨镜头推算。") from exc
        raise
    rate = fps or ctx.get("fps")
    if corrections is None:
        if calibration is not None:
            raise ValueError("请先从原片重算或读取最近一次解析。")
        obs = observe(ctx["files"],rate)
    else:
        if not source_id or source_id[0]!=key or source_id[1]!=mode or source_id[2]!=fps:
            raise ValueError("动作或模式已变化，请先重新解析。")
        previous = bvh.parents[4]/source_id[3]/"source_motion.json"
        stored = json.loads(previous.read_text(encoding="utf-8"))
        old = stored["result"].get("metric")
        if old and calibration is None:
            calibration = (old["first"],old["last"],old["meters"])
        if calibration is not None and stored.get("version",0)<4:
            raise ValueError("历史版本请先从原片重算，核对支撑后再标定。")
        obs = stored["observations"] if stored.get("version",0)>=3 else observe(ctx["files"],rate)
    return write_result(bvh,ctx,obs,mode,corrections,calibration=calibration)


def finish_capture(key, observations, mode):
    bvh = available_runs().get(key)
    if bvh is None:
        raise ValueError("缺少可配对的 Dog 骨架。")
    return write_result(bvh, load_context(key), observations, mode)


def setup_source_review(gr, run, downloads, history):
    with gr.Accordion("原视频运动解析 · Dog 旧动作重算与支撑复核", open=False):
        gr.Markdown("使用与骨架逐帧对应的单镜头原片。跟拍优先测量脚边地面，建议先选 SAM 主体。"
                    "可读取最近一次解析，或使用当前肩髋标记从原片重算。"
                    "每次重算生成独立版本，ARP 默认使用最近的修正。")
        with gr.Row():
            mode = gr.Dropdown(MODES[:-1], value=MODES[0], label="机位与运动方式")
            fps = gr.Number(value=0, minimum=0, maximum=240, label="原片 FPS（0 自动读取）")
            restore = gr.Button("读取最近一次解析")
            analyze = gr.Button("从原片重算", variant="primary")
        source_id = gr.State()
        with gr.Row():
            clip = gr.Video(label="逐帧观测与回投影", interactive=False, height=330)
            model = gr.Model3D(label="求解后的 3D 动作")
        report = gr.Textbox(label="解析结果", interactive=False)
        table = gr.Dataframe(headers=["爪","踩稳区间","接地滑动区间"], datatype=["str"]*3,
                             type="array", interactive=True, label="支撑复核 · 从第 1 帧计，例 1-12,15-20；无接触填 -")
        with gr.Row():
            apply = gr.Button("按表格重新求解并保存新版本")
            package = gr.File(label="下载解析动作包", interactive=False)
        with gr.Accordion("步幅标定 · 可选", open=False):
            gr.Markdown("先重算或读取本版解析。选一段直线行进，填入两帧之间**骨盆在地面上的实际净位移**。"
                        "使用片段内帧号，不适用于原地循环。没有实测距离时保留模型单位。"
                        "标定采用当前支撑表，仅换算数据并估计动态支撑比例，动画保持原比例。")
            with gr.Row():
                first = gr.Number(label="起帧",value=1,minimum=1,precision=0)
                last = gr.Number(label="止帧（0 为末帧）",value=0,minimum=0,precision=0)
                meters = gr.Number(label="实测距离（米，0 取消标定）",value=0,minimum=0)
                calibrate = gr.Button("按实测距离保存新版本")
            gr.Markdown("按表格修订时沿用已保存的距离。从原片重算会清除标定。"
                        "快跑建议用原帧率的连续侧拍片段，选择 SAM 主体并保留脚下地面。"
                        "从动作包查看逐帧支撑表 source_tracks.csv、同足跨步表 strides.csv。"
                        "高速侧向跟拍且地面可跟踪时，contact_windows.csv 列出接触候选和锁定区间，均含首尾帧。")
        outputs = [clip, model, report, table, package, source_id]
        def display(key, mode, fps, directory, note, rows, metric=None):
            return (str(directory/"source_review.mp4"), str(next(directory.glob("*_mesh.glb"))),
                    note, rows, str(next(directory.glob("*.zip"))),
                    (key,mode,fps,directory.name,metric), history(key))

        def solve(key, mode, fps, rows=None, previous=None):
            try:
                return display(key, mode, fps, *saved_analysis(key,mode,fps,rows,previous))
            except (ValueError, OSError) as exc:
                raise gr.Error(str(exc)) from exc

        def scale_result(key, mode, fps, rows, previous, first, last, meters):
            if not previous or not rows:
                raise gr.Error("请先从原片重算或读取最近一次解析。")
            try:
                saved = saved_analysis(key,mode,fps,rows,previous,(first,last,meters))
                return display(key,mode,fps,*saved)
            except (ValueError, OSError) as exc:
                raise gr.Error(str(exc)) from exc

        def latest(key):
            bvh = available_runs().get(key)
            if not bvh:
                raise gr.Error("请选择 Dog 动作。")
            record = max(bvh.parents[4].glob("root_source_*/source_motion.json"),
                         key=lambda p:p.stat().st_mtime_ns,default=None)
            if record is None:
                raise gr.Error("未找到解析记录，请先从原片重算。")
            src = json.loads(record.read_text(encoding="utf-8"))
            saved_mode = src["requested_mode"]
            rate = src["observations"]["fps"]
            rows = edit_rows(np.array(src["result"]["states"]))
            return (*display(key,saved_mode,rate,record.parent,src["summary"],rows,
                             src["result"].get("metric")),saved_mode,rate)

        def show_scale(previous):
            metric = previous[4] if previous else None
            if metric:
                return metric["first"],metric["last"],metric["meters"]
            return 1,0,0

        def reset():
            return None,None,"",[],None,None

        run.change(lambda: (*reset(),1,0,0), outputs=outputs+[first,last,meters], queue=False)
        mode.input(reset, outputs=outputs, queue=False)
        fps.input(reset, outputs=outputs, queue=False)
        restore.click(latest, inputs=run, outputs=outputs+[downloads,mode,fps], api_name="load_source_motion").success(
            show_scale, inputs=source_id, outputs=[first,last,meters], queue=False, api_name=False)
        analyze.click(solve, inputs=[run,mode,fps], outputs=outputs+[downloads], api_name="analyze_source").success(
            show_scale, inputs=source_id, outputs=[first,last,meters], queue=False, api_name=False)
        apply.click(solve, inputs=[run,mode,fps,table,source_id], outputs=outputs+[downloads],
                    api_name="revise_source_motion")
        calibrate.click(scale_result, inputs=[run,mode,fps,table,source_id,first,last,meters],
                        outputs=outputs+[downloads], api_name="calibrate_source_motion")
