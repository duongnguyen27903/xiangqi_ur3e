import json, unittest
from pathlib import Path
import numpy as np
from vision.contact_reference import fit_contact_reference,contact_z_mm
from robot_controller.pick_place import PickPlace

class ContactReferenceTests(unittest.TestCase):
    def test_real_four_points(self):
        data=json.loads((Path(__file__).resolve().parents[1]/'config/pendant_corners_20261203.json').read_text(encoding="utf-8"))
        ref=fit_contact_reference(data)
        self.assertAlmostEqual(ref['mean_z_mm'],6.5075)
        self.assertEqual(ref['range_z_mm'],[6.46,6.55])
        self.assertEqual(ref['reference_z_mm'],6.46)
        self.assertEqual(ref['reference_corner'],'P4')
        self.assertAlmostEqual(ref['corner_delta_z_mm']['P2'],.09)
        self.assertFalse(ref['motion_authorized'])
        self.assertFalse(ref['physical_surface_validated'])
    def test_taught_absolute_z_and_transfer_slope(self):
        d={'poses':{k:[x,y,6+.001*x+.002*y] for k,x,y in [('P1',0,0),('P2',100,0),('P3',100,100),('P4',0,100)]}}
        ref=fit_contact_reference(d)
        pose=lambda x,y,z:[x,y,z,0,3.139,0]
        reg={'measured_contact_reference':ref,'cells':[{'cell':'E4','reference_tcp_pose_m_rad':pose(.01,.01,.00675)},{'cell':'E5','reference_tcp_pose_m_rad':pose(.01,.05,.00675)}]}
        data={'samples':{r:{'cell':'E4','tcp_m_rad':pose(.01,.01,.00605),'offset_xyz_mm':[0,0,-.7]} for r in ('pick','place')}}
        a,b=PickPlace.targets(reg,data,'E4','E5')
        self.assertAlmostEqual(a[2],.00605)
        self.assertAlmostEqual(b[2],.00613)
        self.assertAlmostEqual(contact_z_mm(ref,[10,50]),6.11)
    def test_degenerate_rejected(self):
        with self.assertRaises(ValueError):fit_contact_reference({'poses':{k:[0,0,1] for k in ('P1','P2','P3','P4')}})
