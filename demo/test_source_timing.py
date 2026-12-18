"""Short contact intervals in the source footage and guard rails for the solver."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import sparse
from source_timing import (running_view, exposure_camera, temporal_paws, timed_contact,
                           reachable_window, coupled_contact_motion, write_windows)
from multi_paw import limb_anchor


class TestTiming(unittest.TestCase):
    def setUp(self):
        n=9
        self.obs={"fps":30., "stature":1., "size":[640,360],
                  "camera_info":{"plane":"地面","measured":[False]+[True]*(n-1)}}
        self.dupe=np.zeros(n,bool)
        self.valid=np.ones(n,bool)
        self.camera=np.column_stack([-10.*np.arange(n),np.zeros(n)])
        self.torso=np.ones((n,2,2))*200.
        self.p=np.zeros((n,4,3))
        self.p[:,:,0]=self.camera[:,0,None]/100.
        self.xy=np.broadcast_to(self.camera[:,None,:]+[250,270],(n,4,2)).copy()
        self.score=np.ones((n,4))
        self.h=np.zeros_like(self.score)
        self.sweep=np.zeros_like(self.h,bool)
        self.flight=np.zeros(n,int)
        self.body={"trunk":np.zeros((n,3))}

    def contact(self):
        return timed_contact(self.obs,self.xy,self.score,self.torso,self.p,self.h,
                             100.,self.camera,self.valid,self.dupe,self.h,self.sweep,self.flight)

    def test_lateral_gate(self):
        forward=np.tile([1.,0.,0.],(9,1))
        def active():
            return running_view(self.obs,self.torso,self.camera,self.valid,self.dupe,100.,forward)
        self.assertTrue(active())
        forward*=-1
        self.assertFalse(active())
        forward*=-1
        self.camera*=.3
        self.assertFalse(active())
        self.camera*=4
        self.obs["camera_info"]["plane"]="背景"
        self.assertFalse(active())

    def test_elapsed_road_and_missing(self):
        self.dupe[3]=True
        self.camera[3]=self.camera[2]
        self.camera[4:,0]+=10.
        self.obs["camera_info"]["measured"][4]=False
        cam=exposure_camera(self.obs,self.camera,self.valid,self.dupe)
        self.assertEqual(cam[3,0],cam[2,0])
        self.assertEqual(cam[4,0]-cam[2,0],-20.)
        self.valid[3]=False
        np.testing.assert_array_equal(exposure_camera(self.obs,self.camera,self.valid,self.dupe),self.camera)

    def test_never_bridge_swing_flight_or_dropout(self):
        self.assertTrue(self.contact().all())
        self.dupe[[1,3,5,7]]=True
        self.sweep[1,2]=True
        self.valid[3]=False
        self.flight[5]=2
        self.score[7,3]=0.
        mask=self.contact()
        self.assertFalse(mask[1,2] or mask[3].any() or mask[5].any() or mask[7,3])
        self.assertTrue(mask[1,3] and mask[7,2])

    def test_no_plants_on_one_image_or_low_forward_swing(self):
        self.dupe[1:]=True
        self.assertFalse(self.contact().any())
        self.dupe[:]=False
        self.p[:,2,0]*=-1
        self.xy[:,3,0]=1.
        mask=self.contact()
        self.assertTrue(mask[:,:2].all())
        self.assertFalse(mask[:,2:].any())

    def test_rejected_forward_step_between_plants_splits_the_lock(self):
        self.xy[4:,2,0]+=25.
        mask=self.contact()
        self.assertTrue(mask[:3,2].all() and mask[5:,2].all())
        self.assertFalse(mask[3:5,2].any())
        self.assertTrue(mask[:,3].all())

    def test_unique_tip_at_crossing(self):
        self.obs["frames"]=[{"subject":{"tips":[[200,206]]}} for _ in self.p]
        self.dupe[1]=True
        xy,score=temporal_paws(self.obs,self.torso,100.,self.p*0,self.body,self.dupe,self.score)
        np.testing.assert_equal((score>0).sum(1),1)
        np.testing.assert_array_equal(xy[0],xy[1])
        np.testing.assert_array_equal(score[0],score[1])

    def test_limit_reach(self):
        def choose():
            return reachable_window(self.score>0,self.obs,self.p,self.body,self.torso,100.,
                                    self.camera*0,self.score,self.dupe)
        locks=choose()
        self.assertTrue(locks.any())
        for j in range(4):
            idx=np.flatnonzero(locks[:,j])
            self.assertTrue(np.all(np.diff(idx)==1))
            self.assertLessEqual(np.ptp(self.p[idx,j,0]),.300001)
        self.dupe[1:]=True
        self.assertFalse(choose().any())

    def test_limb_anchor(self):
        anchor=np.array([.1,0.,0.])
        revised=limb_anchor(anchor,np.zeros((2,3)),np.zeros(2),.15,
                            np.tile([.20,-.2,0.],(2,1)),.31)
        self.assertLessEqual(np.linalg.norm(revised),.15001)
        self.assertLessEqual(np.linalg.norm(revised+[.20,-.20,0.]),.31001)

    def test_no_inertia_change_during_flight_or_reverse(self):
        n=len(self.p)
        eye=sparse.eye(n,format="csr")
        second=eye[:-2]+eye[2:]-2*eye[1:-1]
        original=-self.p[:,0].copy()
        original[4,0]+=.025
        for sign,air in [(-1,0),(1,1)]:
            delta=original.copy()
            coupled_contact_motion(delta,self.body["trunk"],self.p,self.score>0,self.score,
                                   original[:,0],eye,second,[(0,2,1),(5,8,2)],np.tile([sign,0,0],(n,1)),
                                   self.valid,self.dupe,self.flight+air,1.,30.)
            np.testing.assert_array_equal(delta,original)

    def test_window_records_both_locks(self):
        mask=self.score<0
        mask[1:5,2]=True
        auto=mask.copy()
        auto[1]=False
        final=auto.copy()
        final[4]=False
        self.dupe[3]=True
        self.obs["clip"]={"source_first":100}
        d=dict(valid=self.valid,duplicate=self.dupe,contact_candidates=mask,
               auto_locks=auto,states=final*2)
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/"intervals.csv"
            write_windows(out,d,self.obs,list("ABCD"))
            with out.open(encoding="utf-8-sig") as f:
                row=list(csv.reader(f))[1]
            self.assertEqual(row,["C","2","5","101","104","3","100","105","102–104","102–103"])


if __name__=="__main__":
    unittest.main()
