"""Pose capture must not depend on live camera visibility; no hardware needed."""
import ast
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import numpy as np
import yaml
from vision.fixed_camera import FixedCamera, FIT, CHECK, rc


class PoseOcclusionTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        (self.root/'config').mkdir()
        (self.root/'config/ur3e_real.yaml').write_text('robot:\n  ip: 192.168.1.10\n', encoding="utf-8")
        self.f=FixedCamera(self.root/'board_session.json')
        self.img=np.zeros((600,800,3),np.uint8)
        self.p=np.array([[180,70],[580,90],[150,520],[610,540]],float)
        self.f.observe(self.img,self.p,[.2]*4); self.f.freeze(True)
        self.client=Mock(); self.client.isConnected.return_value=True
        self.client.getActualTCPSpeed.return_value=[0.]*6
        self.client.getActualTCPPose.return_value=self.pose('A0')
        module=ast.parse((Path(__file__).resolve().parents[1]/'app.py').read_text(encoding='utf-8'))
        module.body=[n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='capture_pose']
        env=dict(np=np,yaml=yaml,time=Mock(),fixed=self.f,work_lock=threading.RLock(),ROOT=self.root)
        exec(compile(module,'app.py','exec'),env)
        self.capture=env['capture_pose']
        self.rtde=types.ModuleType('rtde_receive'); self.rtde.RTDEReceiveInterface=Mock(return_value=self.client)
    def pose(self,c):
        r,k=rc(c); return [.1+.035*k,-.4+.035*r,.03,0,3.14,0]
    def test_all_seven_points_no_camera(self):
        saved=self.f.data['corners'].copy(); self.f.invalidate()
        for c in FIT+CHECK: self.f.record_pose(c,self.pose(c),True)
        self.assertEqual(set(self.f.data['samples']),set(FIT+CHECK))
        self.assertEqual(saved,self.f.data['corners'])
        report=self.f.report(); self.assertTrue(report['saved_lock']); self.assertFalse(report['locked']); self.assertTrue(report['board_validation']['pass']); self.assertFalse(report['motion_authorized'])
        with self.assertRaises(ValueError): self.f.export(self.root/'export')
        self.f.observe(self.img,self.p,[.2]*4)
        self.assertEqual(len(self.f.cell_table()),90)
    def test_callback_occluded_drift(self):
        self.f.observe(self.img,self.p+20,[.1]*4)
        with patch.dict(sys.modules,{'rtde_receive':self.rtde}): msg,report=self.capture('A0',True)
        self.assertIn('Đã ghi A0',msg); self.assertTrue(report['saved_lock']); self.assertFalse(report['locked']); self.assertEqual(self.f.data['samples']['A0'],self.pose('A0'))
        self.assertEqual(self.client.getActualTCPPose.call_count,5); self.client.disconnect.assert_called_once()
    def test_callback_camera_stopped(self):
        self.f.invalidate()
        with patch.dict(sys.modules,{'rtde_receive':self.rtde}): msg,_=self.capture('A0',True)
        self.assertIn('Đã ghi A0',msg)
    def test_callback_moving_rejected(self):
        self.f.invalidate(); self.client.getActualTCPSpeed.return_value=[.01,0,0,0,0,0]
        with patch.dict(sys.modules,{'rtde_receive':self.rtde}): msg,_=self.capture('A0',True)
        self.assertIn('stationary',msg); self.assertEqual(self.f.data['samples'],{})
        self.client.disconnect.assert_called_once()
    def test_callback_confirmation_required(self):
        self.f.invalidate()
        with patch.dict(sys.modules,{'rtde_receive':self.rtde}): msg,_=self.capture('A0',False)
        self.assertIn('Confirm',msg); self.rtde.RTDEReceiveInterface.assert_not_called()
    def test_no_saved_lock_rejected(self):
        self.f.data['corners']=None
        with patch.dict(sys.modules,{'rtde_receive':self.rtde}): msg,_=self.capture('A0',True)
        self.assertIn('Lock board corners first',msg); self.rtde.RTDEReceiveInterface.assert_not_called()
    def test_stale_frame_does_not_block_pose(self):
        self.f.latest=(time.monotonic()-10,*self.f.latest[1:])
        self.f.record_pose('A0',self.pose('A0'),True)
        self.assertFalse(self.f.report()['locked'])
        with self.assertRaises(ValueError): self.f.export(self.root/'export')
