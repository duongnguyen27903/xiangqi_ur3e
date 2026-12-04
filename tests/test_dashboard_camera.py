import ast
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock
import numpy as np
from vision.fixed_camera import FixedCamera
from vision.dashboard_camera import camera_health, locked_camera_view

class DashboardCameraTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        self.fixed=FixedCamera(Path(t.name)/'session.json')
        self.img=np.full((400,600,3),90,np.uint8)
        self.corners=np.array([[90,70],[510,70],[90,330],[510,330]],float)
    def observe(self):
        self.fixed.remember_raw(self.img)
        self.fixed.observe(self.img,self.corners,[.6]*4)
    def test_health_unstarted_stale_and_live(self):
        self.assertIn('Chưa nhận',camera_health(self.fixed))
        self.observe(); self.assertIn('chưa khóa',camera_health(self.fixed))
        self.assertIn('ảnh cũ',camera_health(self.fixed,self.fixed.raw[0]+6))
        self.fixed.freeze(True); self.assertIn('đang đạt',camera_health(self.fixed))
        self.fixed.invalidate(); self.assertIn('chưa có 4 góc',camera_health(self.fixed))
    def test_real_snapshot_preserves_input(self):
        self.observe(); self.fixed.freeze(True)
        img,note=locked_camera_view(self.fixed)
        self.assertEqual(img.shape,self.img.shape);self.assertIn('SNAPSHOT CAMERA',note)
        self.assertTrue(np.any(img!=self.img));np.testing.assert_array_equal(self.fixed.raw[1],self.img)
    def test_stale_snapshot_falls_back_to_schematic(self):
        self.observe(); self.fixed.freeze(True); self.fixed.raw=(time.monotonic()-6,self.img)
        img,note=locked_camera_view(self.fixed);self.assertIn('SƠ ĐỒ LƯU',note)
        self.assertIsNotNone(img)
    def test_resolution_mismatch_is_not_live(self):
        self.observe(); self.fixed.freeze(True);self.fixed.remember_raw(np.zeros((480,640,3),np.uint8))
        _,note=locked_camera_view(self.fixed);self.assertIn('Độ phân giải',note);self.assertIn('SƠ ĐỒ LƯU',note)
    def test_drift_snapshot_warns(self):
        self.observe();self.fixed.freeze(True);self.fixed.observe(self.img,self.corners+20,[.6]*4)
        _,note=locked_camera_view(self.fixed);self.assertIn('khóa chưa đạt',note)
    def test_no_saved_lock_fails(self):
        self.observe()
        with self.assertRaises(ValueError):locked_camera_view(self.fixed)
    def test_one_camera_one_stream_and_shared_layout(self):
        root=Path(__file__).resolve().parents[1]; text=(root/'app.py').read_text(encoding='utf-8'); tree=ast.parse(text)
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,(ast.Attribute,ast.Name))]
        cams=[n for n in calls if getattr(n.func,'id',None)=='dashboard_image' and any(k.arg=='streaming' for k in n.keywords)]
        streams=[n for n in calls if getattr(n.func,'attr',None)=='stream'];self.assertEqual(len(cams),1);self.assertEqual(len(streams),1)
        tabs=[n for n in calls if getattr(n.func,'attr',None)=='Tab'];self.assertEqual(len(tabs),7)
        self.assertLess(text.index('webcam=dashboard_image'),text.index('with gr.Tabs(selected="camera",elem_id="dashboard-pages")'))
        self.assertIn('position: sticky',(root/'ui/dashboard.css').read_text(encoding="utf-8"))
    def test_navigation_and_header_telemetry_no_hardware_actions(self):
        tree=ast.parse((Path(__file__).resolve().parents[1]/'app.py').read_text(encoding='utf-8'))
        tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('dashboard_tab','dashboard_telemetry')]
        env={'gr':Mock(Tabs=lambda **kw:kw),'live_robot_read':Mock(return_value=(26.75,20,0,100,'OK'))}
        exec(compile(tree,'app.py','exec'),env)
        for name in ('camera','calibration','robot','gripper','pick','survey'):self.assertEqual(env['dashboard_tab'](name),{'selected':name})
        self.assertIn('26.750',env['dashboard_telemetry'](True)[-1])
        env['live_robot_read'].return_value=(None,None,None,None,'stale');self.assertIn('Chưa có dữ liệu mới',env['dashboard_telemetry'](True)[-1])
