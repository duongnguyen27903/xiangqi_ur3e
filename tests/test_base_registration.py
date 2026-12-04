import json, tempfile, unittest, shutil
from pathlib import Path
import numpy as np
from vision.fixed_camera import FixedCamera, CORNERS
from vision.base_registration import BaseRegistration
from vision.pendant_preview import MAPPINGS

ROOT=Path(__file__).resolve().parents[1]
class RegistrationTest(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup)
        self.root=Path(t.name); (self.root/'config').mkdir()
        shutil.copy(ROOT/'config/pendant_corners_20261203.json',self.root/'config')
        self.fixed=FixedCamera(self.root/'calibration_v7/board_session.json')
        self.img=np.zeros((720,640,3),np.uint8); self.p=np.array([[100,100],[500,100],[100,550],[500,550]])
        self.fixed.observe(self.img,self.p,[.15]*4); self.fixed.freeze(True)
        self.fixed.data['profile_id']='p'; self.fixed.save()
        self.reg=BaseRegistration(self.root,self.fixed,'p')
    def test_binding_and_restart(self):
        d,files=self.reg.bind('P3',True)
        self.assertEqual(len(d['cells']),90); self.assertEqual(len(files),2)
        self.assertEqual(d['measured_contact_reference']['reference_z_mm'],6.46)
        self.assertEqual(d['project_datum']['tcp_contact_reference_z_mm'],5.75)
        for cell in d['cells']:
            self.assertAlmostEqual(cell['measured_contact_delta_from_min_mm'],cell['measured_contact_z_mm']-6.46)
            self.assertEqual(cell['project_reference_xyz_mm'][2],5.75)
            self.assertEqual(cell['reference_xyz_mm'][2],6.75)
            self.assertFalse(cell['motion_authorized'])
        self.assertIn('measured_contact_z_mm',self.reg.csv_path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(d['mapping'],dict(zip(CORNERS,MAPPINGS['P3'])))
        np.testing.assert_allclose([d['cells'][i]['pixel_uv'] for i in [0,8,81,89]],self.p)
        f=FixedCamera(self.fixed.path); r=BaseRegistration(self.root,f,'p')
        self.assertEqual(r.load()['registration_id'],d['registration_id']); self.assertFalse(r.load()['live_camera_check'])
        self.assertFalse(r.cell('A0')['motion_authorized']); self.assertEqual(len(r.json_path.read_text(encoding="utf-8").splitlines())>90,True)
    def test_require_confirmation(self):
        with self.assertRaises(ValueError): self.reg.bind('P3',False)
        self.assertFalse(self.reg.binding.exists())
    def test_occlusion_after_binding(self):
        self.reg.bind('P3',True); self.fixed.invalidate()
        self.assertFalse(self.reg.move('E4','E5')['live_camera_check'])
        with self.assertRaises(ValueError): self.reg.bind('P3',True)
    def test_same_corners_relock_invalidates(self):
        self.reg.bind('P3',True); self.fixed.freeze(True)
        with self.assertRaises(ValueError): self.reg.load()
    def test_profile_mismatch(self):
        self.reg.bind('P3',True)
        with self.assertRaises(ValueError): BaseRegistration(self.root,self.fixed,'other').load()
    def test_changed_dataset(self):
        self.reg.bind('P3',True); d=self.reg.dataset(); d['poses']['P1'][2]+=1
        self.reg.dataset_path.write_text(json.dumps(d), encoding="utf-8")
        with self.assertRaises(ValueError): self.reg.load()
    def test_no_manual_saved_lock(self):
        self.fixed.data['corner_source']='manual'
        with self.assertRaises(ValueError): self.reg.bind('P3',True)
    def test_game_simulation_lookup(self):
        self.reg.bind('P3',True)
        state={'executionMode':'simulation','moveHistory':[{'by':'ROBOT','source':'simulation','from':{'r':4,'c':4},'to':{'r':4,'c':5},'revision':2}]}
        d=self.reg.game_move(state); self.assertEqual(d['from']['cell'],'E4');self.assertEqual(d['to']['cell'],'E5');self.assertFalse(d['motion_authorized'])
        state['executionMode']='hardware'
        with self.assertRaises(ValueError): self.reg.game_move(state)
    def test_archive(self):
        self.reg.bind('P3',True); self.reg.invalidate()
        self.assertFalse(self.reg.binding.exists()); self.assertTrue(self.reg.binding.with_name('binding.json.backup').exists())
    def test_existing_v17_lock_without_id(self):
        self.fixed.data.pop('lock_id',None); self.fixed.save()
        d,_=self.reg.bind('P2',True)
        self.assertEqual(d['mapping']['A0'],'P2')
        self.assertIsNone(d['image_lock']['lock_id'])
    def test_cell_lookup_consistent_with_game(self):
        self.reg.bind('P1',True)
        d=self.reg.move('A0','J8')
        self.assertEqual(d['from']['reference_xyz_mm'],self.reg.cell('A0')['reference_xyz_mm'])
        self.assertFalse(d['coordinate_validation_pass'])
        self.assertFalse(d['to']['motion_authorized'])
