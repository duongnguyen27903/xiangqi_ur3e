import tempfile, unittest
from pathlib import Path
import numpy as np
from vision.fixed_camera import FixedCamera, matrix, grid_pixels, transform, rc, FIT, CHECK, CORNERS, assess
from vision.yolo_detector import PieceDetection

class V7Test(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name); self.f=FixedCamera(self.path/'session.json')
        self.img=np.zeros((600,800,3),np.uint8); self.p=np.array([[180,70],[580,90],[150,520],[610,540]],float)
        for _ in range(8): self.f.observe(self.img,self.p,[.9]*4)
        self.f.freeze(True)
    def pose(self,c):
        r,k=rc(c); return [.1+.035*k,-.4+.035*r,.03,0,3.14,0]
    def calibrate(self):
        for c in FIT+CHECK: self.f.record_pose(c,self.pose(c),True)
        m=self.f.locked()
        for c in ('E4','B7','I1'):
            r,k=rc(c); self.f.record_board_pixel(c,transform(np.linalg.inv(m),[[k,r]])[0],True)
    def test_projective_roundtrip(self):
        m=matrix(self.p,self.img.shape); px=grid_pixels(m)
        self.assertEqual(px.shape,(90,2)); self.assertTrue(np.allclose(px[[0,8,81,89]],self.p,atol=1e-4))
        self.assertTrue(np.allclose(transform(m,px),[(c,r) for r in range(10) for c in range(9)]))
    def test_reject_crossed(self):
        with self.assertRaises(ValueError): matrix(self.p[[0,3,2,1]],self.img.shape)
    def test_drift_blocks(self):
        self.f.observe(self.img,self.p+10,[.9]*4)
        with self.assertRaises(ValueError): self.f.cell_table()
    def test_low_score_diagnostic_only(self):
        self.f.observe(self.img,self.p,[0,.9,.9,.9])
        self.assertEqual(len(self.f.cell_table()),90)
    def test_not_validated_without_checks(self):
        for c in FIT: self.f.record_pose(c,self.pose(c),True)
        self.assertFalse(self.f.report()['board_validation']['pass'])
        self.assertEqual(len(self.f.cell_table()),90)
    def test_export_and_reload(self):
        self.calibrate(); self.assertTrue(self.f.report()['board_validation']['pass']); self.assertTrue(self.f.report()['board_pixel_validation']['pass'])
        import json
        j,c=self.f.export(self.path/'export'); data=json.loads(Path(j).read_text(encoding="utf-8")); self.assertTrue(data['coordinate_validation_pass']); self.assertFalse(data['motion_authorized']); self.assertEqual(len(data['cells']),90)
        self.assertEqual(len(Path(c).read_text(encoding="utf-8").splitlines()),91)
        f=FixedCamera(self.path/'session.json'); f.observe(self.img,self.p,[.9]*4); self.assertEqual(len(f.cell_table()),90)
    def test_bad_check_and_refit(self):
        self.calibrate(); p=self.pose('J8'); p[2]+=.01; self.f.record_pose('J8',p,True); self.assertFalse(self.f.report()['board_validation']['pass'])
        self.f.record_pose('A0',self.pose('A0'),True); self.assertNotIn('J8',self.f.data['samples'])
    def test_top_plane_separate(self):
        self.calibrate(); top=self.p+np.array([[-5,-5],[5,-5],[-5,5],[5,5]])
        for c,uv in zip(CORNERS,top): self.f.record_top(c,uv,True)
        m=self.f.top_matrix()
        for c in ('E4','B7','I1'):
            r,k=rc(c); self.f.record_top(c,transform(np.linalg.inv(m),[[k,r]])[0],True)
        self.assertTrue(self.f.top_report()['pass'])
        u,v=transform(np.linalg.inv(m),[[4.1,4]])[0]; d=PieceDetection('red_cannon',.95,(u-10,v-10,u+10,v+10))
        out=self.f.piece_candidates([d]); self.assertEqual(out[0]['cell'],'E4'); self.assertAlmostEqual(out[0]['board_reference_xyz_m'][0],.2435,places=5); self.assertEqual(self.f.piece_candidates([d,d]),[])
    def test_board_pixel_reject(self):
        self.calibrate(); self.f.record_board_pixel('E4',(10,10),True); self.assertFalse(self.f.board_pixel_report()['pass'])
    def test_pose_confirmation(self):
        with self.assertRaises(ValueError): self.f.record_pose('A0',self.pose('A0'),False)
    def test_resolution_change(self):
        self.f.observe(np.zeros((620,820,3),np.uint8),self.p,[.9]*4)
        with self.assertRaises(ValueError): self.f.locked()
    def test_refreeze_clears(self):
        self.calibrate(); self.f.freeze(True); self.assertEqual(self.f.data['samples'],{}); self.assertEqual(self.f.data['board_pixel_checks'],{})
