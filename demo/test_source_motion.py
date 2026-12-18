"""Local regression checks. Run with the project Python: demo/test_source_motion.py."""
import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
from source_motion import (camera_shift, observe, classify, motion_mode, match_feet,
                           edit_rows, edited, body_evidence, global_root, camera_track,
                           ground_shift, flight_evidence, signed_sections, cadence_speed,
                           road_stance)


class VideoMotionTests(unittest.TestCase):
    def test_source_coordinates_and_duplicates(self):
        with tempfile.TemporaryDirectory() as work:
            files = []
            for i,x in enumerate([80,84,84,89]):
                pixels = np.full((160,320,4),220,np.uint8)
                pixels[:,:,3] = 0
                cv2.ellipse(pixels,(x,65),(58,24),0,0,360,(32,30,25,255),-1)
                for step in (-33,33):
                    cv2.line(pixels,(x+step,65),(x+step,130),(32,30,25,255),10)
                file = Path(work)/f"{i}.png"
                self.assertTrue(cv2.imwrite(str(file),pixels))
                files.append(file)
            obs = observe(files,30)
            self.assertEqual([r["duplicate"] for r in obs["frames"]],[False,False,True,False])
            centers = [r["subject"]["centroid"][0] for r in obs["frames"]]
            self.assertAlmostEqual(centers[-1]-centers[0],9)
            # The belly is also a local maximum of the lower outline. Only
            # visible paw tips should survive assignment to the four legs.
            obs["stature"] = 1.
            torso = np.repeat(np.column_stack([centers,np.full(4,65.)])[:,None],2,axis=1)
            p = np.zeros((4,4,3))
            p[:,:,0] = [-.33,-.33,.33,.33]
            p[:,:,1] = -.645
            xy,confidence = match_feet(obs,torso,100.,p,dict(trunk=np.zeros((4,3))),
                                       np.array([False,False,True,False]))
            np.testing.assert_array_equal((confidence>.23).sum(1),[2]*4)
            np.testing.assert_allclose(xy[:,:,1][confidence>.23],135.,atol=1)
            json.dumps(obs,allow_nan=False)
            with self.assertRaises(ValueError):
                observe(files,None)

    def test_background_translation_and_weak_background(self):
        rng = np.random.default_rng(77)
        bg = rng.integers(0,255,(240,400),dtype=np.uint8)
        moved = cv2.warpAffine(bg,np.float32([[1,0,3],[0,1,-2]]),(400,240))
        np.testing.assert_allclose(camera_shift(bg,moved,[130,80,140,110]),[3,-2],atol=.15)
        flat = np.zeros_like(bg)
        self.assertIsNone(camera_shift(flat,flat,[100,60,150,90]))
        missing = dict(frames=[dict(camera=None)]*12,fps=30)
        with self.assertRaisesRegex(ValueError,"背景"):
            motion_mode(missing,"跟随机位",None,None,None,None,np.zeros(12,bool),160)

    def test_low_rear_swing_veto(self):
        # The predicted leg retracts in local coordinates. Only the original
        # image shows that the rear paw is actually sweeping forward.
        n = 12
        obs = dict(fps=30,stature=1.)
        p = np.zeros((n,4,3))
        p[:,:,0] = -.05*np.arange(n)[:,None]
        h = np.zeros((n,4))
        xy = np.zeros((n,4,2))
        xy[:,:,0] = -5*np.arange(n)[:,None]
        xy[:,2,0] *= -1
        xy[:,:,1] = 130
        yes = np.ones(n,bool)
        states,_,stride,_,sweep = classify(obs,p,h,np.zeros((n,2,2)),
                    np.tile([1.,0.],(n,1)),100,xy,np.ones_like(h),np.zeros((n,2)),yes,yes,~yes)
        self.assertTrue(sweep[1:-1,2].all())
        self.assertTrue((states[1:-1,2]==0).all())
        self.assertTrue((states[:,3]==2).all())
        self.assertGreater(stride,0)

    def test_no_invented_support_and_bad_pair(self):
        n=9
        body=dict(root=np.zeros((n,3)))
        with self.assertRaisesRegex(ValueError,"帧数"):
            body_evidence(dict(frames=[{}]),body)
        v=np.zeros(n,bool)
        with self.assertRaisesRegex(ValueError,"支撑"):
            global_root(None,np.zeros((n,4)),body,None,1.,None,None,v,0.,
                        np.zeros((n,4),int),None,~v,v,30,None)

    def test_parallax_measurement_and_short_dropouts(self):
        # The subject is moving alongside a near road and a distant wall.
        rng=np.random.default_rng(20)
        ref=rng.integers(0,255,(360,640),dtype=np.uint8)
        warped=np.roll(ref,2,axis=1)
        warped[235:]=np.roll(ref[235:],14,axis=1)
        flow=ground_shift(ref,warped,np.zeros_like(ref,bool),315)
        self.assertAlmostEqual(flow[0],14,delta=.1)
        rows=[dict(camera=[2,0],ground_flow=flow if i%4 else None) for i in range(41)]
        obs=dict(frames=rows,fps=30)
        duplicate=np.zeros(41,bool)
        duplicate[13]=True
        shift,good=camera_track(obs,duplicate)
        self.assertTrue(good)
        self.assertEqual(obs["camera_info"]["plane"],"地面")
        self.assertAlmostEqual(shift[:,0].sum(),39*14)
        self.assertTrue(obs["camera_info"]["interpolated"][4])
        self.assertFalse(obs["camera_info"]["interpolated"][13])

    def test_no_extrapolation_across_long_gap(self):
        n=61
        obs=dict(fps=30,frames=[dict(camera=None if 21<=i<=34 else [2,0]) for i in range(n)])
        _,good=camera_track(obs,np.zeros(n,bool))
        self.assertFalse(good)

    def test_direction_and_cadence_are_local(self):
        n=40
        cycle=np.ones(n,bool)
        fwd=np.tile([1.,0.],(n,1))
        votes=np.ones((n-1,4))*.06
        votes[20:]=-.10
        prop=np.ones((n,4))*.05
        prop[20:]=-.1
        signs,stroke,sections=signed_sections(dict(period_track=[12]*20+[6]*20),
            cycle,~cycle,votes,np.ones_like(votes,bool),np.zeros((n,4,3)),fwd,prop)
        speeds=signs*cadence_speed(signs[:,None]*stroke,np.ones_like(stroke,bool),sections)
        np.testing.assert_allclose(speeds[:20],.05)
        np.testing.assert_allclose(speeds[20:],-.10)
        with self.assertRaisesRegex(ValueError,"方向"):
            signed_sections(dict(),cycle,~cycle,votes*0,np.ones_like(votes,bool),
                            np.zeros((n,4,3)),fwd,prop)

    def test_two_frame_road_contact_needs_real_retreat(self):
        road=np.array([[0.,0.],[40.,0.]])
        xy=np.repeat(road[:,None],4,axis=1)
        pose=np.zeros((2,4,3))
        pose[1,:,0]=[.15,-.15,.15,.15]
        ground=np.ones((2,4),bool)
        xy[1,2,0]=12.
        confidence=np.ones_like(ground,float)
        confidence[1,3]=0.
        result=road_stance(dict(fps=15,stature=1.),xy,pose,np.zeros((2,2,2)),
                           road,ground,ground,np.ones(2,bool),confidence,250)
        np.testing.assert_array_equal(result,[[True,False,False,False]]*2)

    def test_slow_airborne_apex_and_occlusion(self):
        n=93
        obs=dict(fps=30,stature=1.)
        yes=np.ones(n,bool)
        center=np.zeros((n,2,2))
        foot=np.zeros((n,4,2))
        rise=30*np.maximum(0,1-((np.arange(n)-46)/26)**2)
        center[:,:,1]=155-rise[:,None]
        foot[:,:,1]=200-rise[:,None]
        camera=np.zeros((n,2))
        pose=np.zeros((n,4,3))
        body=dict(trunk=np.zeros((n,3)),com=np.zeros((n,3)))
        fwd=np.tile([1.,0.],(n,1))
        for visible,level in [(4,2),(3,1),(2,0)]:
            score=np.ones((n,4))
            score[rise>0,visible:]=0.
            flight,extra=flight_evidence(obs,center,100.,foot,score,camera,yes,~yes)
            self.assertEqual(flight[46],level)
            if level:
                states,_,stride,_,_=classify(obs,pose,score*0,center,fwd,100.,foot,
                                             score,camera,~yes,yes,~yes,extra)
                self.assertFalse((states[46]==2).any())
                root=global_root(pose,score*0,body,center,100.,fwd,camera,~yes,stride,states,
                                 score,yes,~yes,30,center.mean(1),flight)
                self.assertAlmostEqual(root[46,1]-root[0,1],.3,delta=.02)
        foot[:,0,1]=200.
        flight,_=flight_evidence(obs,center,100.,foot,np.ones_like(score),camera,yes,~yes)
        self.assertFalse(flight.any())

    def test_edit_roundtrip_and_conflict(self):
        states=np.array([[2,1,0,-1],[2,1,1,-1],[0,2,1,0]])
        rows=edit_rows(states)
        np.testing.assert_array_equal(edited(rows,len(states)),np.maximum(states,0))
        rows[0][2]="1-2"
        with self.assertRaisesRegex(ValueError,"重叠"):
            edited(rows,len(states))


if __name__=="__main__":
    unittest.main()
