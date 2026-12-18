"""Check skinned geometry against Y=0, for native MoCapAnything Dog mesh GLBs."""
from pathlib import Path
import argparse
import csv
import json

import numpy as np
from pygltflib import GLTF2
from scipy.spatial.transform import Rotation

DEFAULT_FEET = ('Bip01_L_Hand', 'Bip01_R_Hand', 'Bip01_L_Foot', 'Bip01_R_Foot')


def measure(path):
    g = GLTF2().load_binary(str(path))
    blob = g.binary_blob()
    def read(i):
        a = g.accessors[i]
        view = g.bufferViews[a.bufferView]
        assert not a.sparse and not a.normalized
        width = {'SCALAR':1, 'VEC3':3, 'VEC4':4, 'MAT4':16}[a.type]
        dtype = np.dtype({5121:'u1', 5123:'<u2', 5125:'<u4', 5126:'<f4'}[a.componentType])
        return np.ndarray((a.count,width), dtype, buffer=blob,
                          offset=(a.byteOffset or 0)+(view.byteOffset or 0),
                          strides=(view.byteStride or width*dtype.itemsize,dtype.itemsize))
    assert len(g.skins) == len(g.meshes) == len(g.animations) == 1
    skin, anim = g.skins[0], g.animations[0]
    idx = {node: j for j, node in enumerate(skin.joints)}
    names = [g.nodes[node].name for node in idx]
    scene_roots = g.scenes[g.scene or 0].nodes
    times = read(anim.samplers[0].input).ravel()
    assert len(times) > 0 and (np.diff(times) > 0).all()
    local = np.tile(np.eye(4), (len(times), len(idx), 1, 1))
    for node, j in idx.items():
        n = g.nodes[node]
        assert not n.matrix and (not n.scale or n.scale == [1, 1, 1])
        local[:, j, :3, 3] = n.translation or [0, 0, 0]
        if n.rotation:
            local[:, j, :3, :3] = Rotation.from_quat(n.rotation).as_matrix()
    for ch in anim.channels:
        j = idx[ch.target.node]
        s = anim.samplers[ch.sampler]
        assert np.array_equal(times, read(s.input).ravel())
        track = read(s.output)
        if ch.target.path == 'translation':
            local[:, j, :3, 3] = track
        elif ch.target.path == 'rotation':
            local[:, j, :3, :3] = Rotation.from_quat(track).as_matrix()
        else:
            raise ValueError('Only rigid joint tracks are supported')
    world = np.zeros_like(local)
    children = [[idx[n] for n in (g.nodes[node].children or [])] for node in idx]
    def walk(j, parent):
        world[:, j] = parent @ local[:, j]
        for k in children[j]:
            walk(k, world[:, j])
    for node in scene_roots:
        if node in idx:
            walk(idx[node], np.eye(4))
    assert (world[:, :, 3, 3] == 1).all()
    skinning = world @ read(skin.inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1)
    def family(name):
        branch = [names.index(name)]
        for k in branch:
            branch.extend(children[k])
        return branch
    groups = {
        '胸腹': [names.index('Bip01_Spine'+s) for s in ('', '1', '2', '3')],
        '胸部': [names.index('Bip01_Spine'+s) for s in ('2', '3')],
        '腹部': [names.index('Bip01_Spine'+s) for s in ('', '1')],
        '骨盆': [names.index('Bip01_Pelvis')],
        '后腿上部': [names.index('Bip01_'+side+'_Thigh') for side in ('L', 'R')],
        '头部': family('Bip01_Head'),
        '尾部': family('Bip01_Spine0_Tail'),
        '前臂': [names.index('Bip01_'+side+'_Forearm') for side in ('L', 'R')],
    }
    groups.update({key: family(name) for key, name in zip(('左前爪','右前爪','左后爪','右后爪'), DEFAULT_FEET)})
    groups['四爪'] = sum([family(name) for name in DEFAULT_FEET], [])
    coords, joints, weights = [], [], []
    for p in g.meshes[0].primitives:
        a = p.attributes
        assert not p.targets and getattr(a, 'JOINTS_1', None) is None
        used = np.unique(read(p.indices)) if p.indices is not None else slice(None)
        coords.append(read(a.POSITION)[used])
        joints.append(read(a.JOINTS_0)[used])
        weights.append(read(a.WEIGHTS_0)[used])
    v, j, w = map(np.concatenate, (coords, joints, weights))
    assert np.allclose(w.sum(1), 1, atol=1e-5) and np.isfinite(v).all()
    dominant = j[np.arange(len(j)), w.argmax(1)]
    select = {'全身':np.arange(len(v)), **{key:np.flatnonzero(np.isin(dominant, ids)) for key,ids in groups.items()}}
    vertices = np.column_stack([v, np.ones(len(v))])
    minima = {key:np.empty(len(times)) for key in select}
    owner = []
    for i, row in enumerate(skinning[:, :, 1, :]):
        y = np.einsum('vkj,vj,vk->v', row[j], vertices, w)
        assert np.isfinite(y).all()
        owner.append(names[dominant[y.argmin()]])
        for key, ids in select.items():
            minima[key][i] = y[ids].min()
    return times, minima, owner, float(np.ptp(v[:,1]))
