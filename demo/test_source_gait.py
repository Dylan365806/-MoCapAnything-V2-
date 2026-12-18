"""Regression checks for the Dog gait diagnostics and conditional support shares."""
import json
import unittest
import numpy as np
from scipy import sparse
from multi_paw import reachable_anchor
from source_gait import (support_distribution, distance_scale, strides, foot_plane,
                         local_gains, refine_tracking_inertia)


def scene(n=15):
    paw = np.array([[1, 0, 1], [1, 0, -1], [-1, 0, 1], [-1, 0, -1]], float)
    return (dict(final=dict(com=np.tile([0., 1., 0.], (n, 1))),
                 states=np.full((n, 4), 2), score=np.ones((n, 4)),
                 sole_height=np.zeros((n, 4)), feet_world=np.tile(paw, (n, 1, 1)),
                 valid=np.ones(n, bool), duplicate=np.zeros(n, bool)),
            dict(stature=1., fps=20.))


def check(d, obs, scale=None):
    s = support_distribution(d, obs, scale)
    w, ok = s["support_share"], s["support_valid"]
    assert np.all((w >= 0) & (w <= 1))
    np.testing.assert_allclose(w.sum(axis=1), ok, atol=1e-10)
    assert not np.any(w[np.asarray(d["states"]) != 2])
    assert not np.any(s["support_quality"][~ok])
    assert np.all((s["support_quality"] >= 0) & (s["support_quality"] <= 1))
    assert all((e is not None) == usable for e, usable in zip(s["support_error"], ok))
    np.testing.assert_allclose(np.asarray(s["support_error"], float)[ok],
                               np.linalg.norm(s["support_center"]-s["support_target"], axis=1)[ok])
    json.dumps(s, allow_nan=False, default=lambda a: a.tolist())
    return s


class TestSupport(unittest.TestCase):
    def test_static_transfer(self):
        d, obs = scene()
        s = check(d, obs)
        np.testing.assert_allclose(s["support_share"], .25)
        self.assertFalse(s["support_dynamic"].any())
        x = np.linspace(-.9, .9, len(d["states"]))
        d["final"]["com"][:, 0] = x
        w = check(d, obs)["support_share"]
        np.testing.assert_allclose(w[:, :2].sum(axis=1), (1+x)/2, atol=.001)

    def test_unobserved_slip_swing_and_zero_confidence(self):
        d, obs = scene(9)
        d["states"][0] = [-1, 0, 0, -1]
        d["states"][1] = 1
        d["states"][2] = 0
        d["valid"][3] = False
        d["score"][4] = 0
        d["sole_height"][5] = .1
        d["final"]["com"][6] = np.nan
        d["feet_world"][7] = np.nan
        d["states"][8] = [2, 1, 0, -1]
        s = check(d, obs)
        np.testing.assert_array_equal(s["support_valid"], [False]*8 + [True])
        self.assertLess(s["support_quality"][8], .4)
        np.testing.assert_array_equal(s["support_share"][8], [1, 0, 0, 0])

    def test_review_and_duplicate(self):
        d, obs = scene(4)
        d["solve_weight"] = d["score"].copy()
        d["score"][:] = 0
        d["duplicate"][1] = True
        d["states"][2, 3] = -1
        s = check(d, obs)
        self.assertTrue(s["support_valid"].all())
        self.assertLess(s["support_quality"][1], s["support_quality"][0])
        self.assertIn("待核", s["support_status"][2])

    def test_outside_and_degenerate(self):
        d, obs = scene(2)
        d["final"]["com"][0, 0] = 2
        d["feet_world"][1] = 0
        s = check(d, obs)
        np.testing.assert_allclose(s["support_share"][0], [.5, .5, 0, 0])
        np.testing.assert_allclose(s["support_share"][1], .25)
        np.testing.assert_allclose(s["support_error"], [1, 0], atol=1e-10)
        self.assertLess(s["support_quality"][0], .1)
        self.assertLess(s["support_quality"][1], .4)

    def test_scale_and_time_symmetry(self):
        d, obs = scene()
        d["states"][5:10, 2] = 0
        d["final"]["com"][:, 0] = np.linspace(-.3, .3, 15)
        ref = check(d, obs)
        for k in ["states", "score", "sole_height", "feet_world"]:
            d[k] = d[k][::-1, ::-1]
        d["feet_world"] *= 15
        d["final"]["com"] = d["final"]["com"][::-1]*15
        obs["stature"] *= 15
        np.testing.assert_allclose(check(d, obs)["support_share"][::-1, ::-1],
                                   ref["support_share"], atol=1e-9)

    def test_acceleration_units_and_guard(self):
        d, obs = scene()
        t = (np.arange(15)-7)/obs["fps"]
        d["final"]["com"][:, 0] = 2*t*t
        s = check(d, obs, .5)
        self.assertAlmostEqual(s["support_target"][7, 0], -2/9.81)
        self.assertFalse(s["support_dynamic"][0])
        d["duplicate"][6] = True
        self.assertFalse(check(d, obs, .5)["support_dynamic"][7])
        d["duplicate"][:] = False
        d["final"]["com"][:, 1] = 1-9.81*t*t
        fallback = check(d, obs, .5)
        self.assertFalse(fallback["support_dynamic"].any())
        self.assertLess(fallback["support_quality"][7], .4)
        for scale in [0, -1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                check(d, obs, scale)


class TestMotion(unittest.TestCase):
    def test_stance_reserves_vertical_reach(self):
        track = np.array([[0.,0.,0.],[.1,0.,.1]])
        vertical = np.array([.02,.07])
        center = reachable_anchor(np.zeros(3),track,vertical,.15)
        distance = np.linalg.norm((track-center)[:,[0,2]],axis=1)
        self.assertTrue((np.hypot(distance,vertical)<=.15+1e-7).all())
        track[1,0] = 1.
        previous = np.array([.5,.1,0.])
        np.testing.assert_equal(reachable_anchor(previous.copy(),track,vertical,.15),previous)

    def test_known_meter_baseline(self):
        d,obs = scene()
        t = np.arange(15)/14
        d["final"]["root"] = np.column_stack((3*t, .5*np.sin(9*t), 4*t))
        d["cyclic"] = np.zeros(15,bool)
        self.assertIsNone(distance_scale(d,obs,(1,0,0)))
        self.assertEqual(distance_scale(d,obs,(1,0,2.5))["meters_per_unit"],.5)
        self.assertAlmostEqual(distance_scale(d,obs,(2,9,1.25))["meters_per_unit"],.5)
        for inputs in [(1,1,1),(10,8,2),(1,16,1),(1,2,1),(1,0,-1),(1,0,np.nan)]:
            with self.assertRaises(ValueError):
                distance_scale(d,obs,inputs)
        d["cyclic"][4] = True
        with self.assertRaises(ValueError):
            distance_scale(d,obs,(1,0,2.5))
        d["cyclic"][:] = False
        d["final"]["root"][8:] = d["final"]["root"][6::-1]
        with self.assertRaises(ValueError):
            distance_scale(d,obs,(1,0,2.5))

    def test_paired_stances(self):
        d,obs = scene(115)
        d.update(camera_ok=True,mode="固定机位",cyclic=np.zeros(115,bool),
                 forward=np.tile([1.,0.],(115,1)),solve_weight=d["score"])
        d["states"][:] = 0
        d["feet_world"][:,0,0] = np.arange(115)*.1
        for a in [1,11,21,31,41,51,61,81,91,101]:
            d["states"][a:a+4,0] = 2
        d["states"][95:101,0] = -1
        rows = strides(d,obs,["LF","RF","LH","RH"],.5)
        self.assertEqual(sum(r["included"] for r in rows),7)
        self.assertEqual(len(rows),8)
        self.assertFalse(rows[-2]["included"])
        for row in rows:
            if row["included"]:
                self.assertAlmostEqual(row["meters"],.5)
        d["states"][95:101,0] = 0
        d["duplicate"][95:101] = True
        self.assertEqual(len(strides(d,obs,["LF","RF","LH","RH"],None)),8)

    def test_parallax_gate_and_repeat(self):
        n = 70
        valid = np.ones(n,bool)
        duplicate = np.zeros(n,bool)
        duplicate[20] = True
        cam = np.zeros((n,2))
        cam[:,0] = 6*(np.cumsum(~duplicate)-1)
        obs = dict(stature=1.,fps=20.,camera_info=dict(plane="地面",ground_coverage=1.,
                   measured=(~duplicate).tolist()),frames=[
                   dict(camera=[1.,0.],ground_flow=[6.,0.],subject=dict(box=[0,0,50,150]))
                   for _ in range(n)])
        xy = np.repeat(cam[:,None],4,axis=1)*.8
        xy[:,:,1] = 149
        score = np.ones((n,4))
        p = np.zeros((n,4,3))
        p[:,:,0] = xy[:,:,0]/100
        def adjust():
            return foot_plane(obs,cam,xy,score,p,score*0,valid,duplicate,100.,
                              np.tile([-1.,0.],(n,1)))
        corrected = adjust()
        np.testing.assert_allclose(corrected,cam*.84)
        np.testing.assert_equal(corrected[20],corrected[19])
        score[:,2:] = 0
        np.testing.assert_equal(adjust(),cam)
        score[:] = 1
        for r in obs["frames"]:
            r["camera"] = [6.,0.]
        np.testing.assert_equal(adjust(),cam)

    def test_slow_depth_changes(self):
        data = [(i,j,.75 if i<50 else .95) for i in range(100) for j in range(4)]
        g = local_gains(data,100,.88,20)
        self.assertTrue(np.all((g>=.76)&(g<=1.)))
        self.assertLess(g[10],g[90]-.1)
        self.assertIsNone(local_gains(data[::2],100,.88,20))

    def test_protected_frames(self):
        rng=np.random.default_rng(0)
        n=48
        com=np.zeros((n,3))
        x=.21*np.arange(n)+rng.normal(0,.013,n)
        x[9:12]-=np.array([.31,.69,1.04])
        x[12:]-=1.04
        y=np.zeros(n); y[25:32]=.6*np.sin(np.linspace(0,np.pi,7))
        initial=np.column_stack([x,y,np.arange(n)*.004])
        flight=(y>.01).astype(int)
        identity=sparse.eye(n, format='csr')
        accel=identity[2:]-2*identity[1:-1]+identity[:-2]
        forward=np.broadcast_to(np.array([1.,0.]),(n,2))
        delta=initial.copy()
        refine_tracking_inertia(delta,com,identity,accel,[(2,3,0),(21,22,3),(40,41,2)],forward,np.ones(n,bool),flight,1.,15.)
        np.testing.assert_array_equal(delta[:,1:],initial[:,1:])
        np.testing.assert_array_equal(delta[7:13],initial[7:13])
        np.testing.assert_array_equal(delta[24:33],initial[24:33])
        assert np.any(abs(initial[:,0]-delta[:,0])>1e-5)


if __name__ == "__main__":
    unittest.main()
