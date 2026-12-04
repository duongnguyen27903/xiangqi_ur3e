import json, tempfile, unittest, shutil
from pathlib import Path
import numpy as np
from vision.fixed_camera import FixedCamera, CORNERS, transform
from vision.pendant_preview import candidate_table, MAPPINGS, fit_rectangle
from vision.base_registration import BaseRegistration, fingerprint
from vision.yolo_detector import PieceDetection
ROOT=Path(__file__).resolve().parents[1]

class RectangleMappingTest(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        root=Path(t.name);(root/'config').mkdir()
        shutil.copy(ROOT/'config/pendant_corners_20261203.json',root/'config')
        self.f=FixedCamera(root/'calibration_v7/board_session.json')
        self.img=np.zeros((720,640,3),np.uint8)
        self.p=[[100,100],[500,120],[120,550],[520,570]]
        self.f.observe(self.img,self.p,[.1]*4);self.f.freeze(True)
        self.f.data['profile_id']='p';self.f.save()
        self.reg=BaseRegistration(root,self.f,'p')
    def test_exact_rectangle_every_mapping(self):
        for p in MAPPINGS:
            d=candidate_table(self.reg.dataset(),p)
            q=np.array(list(d['corrected_corners_xyz_mm'].values()))
            u,v=q[1]-q[0],q[2]-q[0]
            self.assertAlmostEqual(float(u@v),0,places=8)
            np.testing.assert_allclose(q[3],q[0]+u+v,atol=1e-9)
            self.assertAlmostEqual(d['fit_rms_mm'],.30432054,places=7)
            self.assertLess(d['fit_max_mm'],.36)
    def test_degenerate(self):
        with self.assertRaises(ValueError):fit_rectangle(np.zeros((4,3)))
    def test_all_grid_pixels_match_base(self):
        for p in MAPPINGS:
            self.reg.bind(p,True);result,m=self.reg.pixel_mapper()
            for cell in result['cells']:
                _,_,xyz=self.reg.project(result,m,cell['pixel_uv'])
                np.testing.assert_allclose(xyz,cell['reference_xyz_mm'],atol=1e-8)
    def test_legacy_binding_reexports_without_reconfirm(self):
        self.reg.bind('P1',True)
        before=self.reg.binding.read_bytes();d,files=self.reg.export()
        self.assertEqual(before,self.reg.binding.read_bytes())
        self.assertEqual(d['geometry_version'],'rectangle_flat_contact_v2')
        self.assertEqual(json.loads(Path(files[0]).read_text(encoding="utf-8"))['geometry_version'],'rectangle_flat_contact_v2')
    def detection(self,uv):
        u,v=uv;return PieceDetection('red_cannon',.9,(u-8,v-8,u+8,v+8))
    def test_subcell_offset(self):
        self.reg.bind('P1',True);d,m=self.reg.pixel_mapper()
        uv=transform(np.linalg.inv(m),[[4.1,3.8]])[0]
        p=self.reg.piece_preview([self.detection(uv)],'E4','E5')
        self.assertEqual(p['source_status'],'unique');self.assertEqual(p['mapping_mode'],'board_plane_approximation')
        np.testing.assert_allclose(p['source']['grid_col_row'],[4.1,3.8])
        self.assertGreater(p['source']['offset_xy_mm'],9)
        self.assertFalse(p['motion_authorized']);self.assertFalse(p['coordinate_validation_pass'])
    def test_duplicate_is_ambiguous(self):
        self.reg.bind('P1',True);d=self.reg.cell('E4');det=self.detection(d['pixel_uv'])
        p=self.reg.piece_preview([det,det],'E4','E5')
        self.assertIsNone(p['source']);self.assertEqual(p['source_status'],'ambiguous')
    def test_top_projection(self):
        self.reg.bind('P1',True)
        for c,uv in zip(CORNERS,np.array(self.p)+[3,4]): self.f.record_top(c,uv,True)
        d,m=self.reg.pixel_mapper(True)
        for cell,rc in [('E4',(4,4)),('B7',(7,1)),('I1',(1,8))]:
            uv=transform(np.linalg.inv(m),[rc])[0];self.f.record_top(cell,uv,True)
        p=self.reg.piece_preview([self.detection(transform(np.linalg.inv(m),[[4,4]])[0])],'E4','E5')
        self.assertEqual(p['mapping_mode'],'piece_top_plane');self.assertTrue(p['top_check_complete'])
        self.assertLess(max(p['top_check_errors_mm'].values()),1e-7)
        self.assertLess(p['source']['offset_xy_mm'],1e-7)
