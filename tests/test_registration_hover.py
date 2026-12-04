import json,tempfile,unittest,shutil
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from vision.fixed_camera import FixedCamera
from vision.base_registration import BaseRegistration
from robot_controller.registration_hover import RegistrationHover,candidate,motion
from test_a0_commissioning import FakeControl

ROOT=Path(__file__).resolve().parents[1]
class Tests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);root=Path(t.name)
        (root/'config').mkdir()
        for n in ['pendant_corners_20261203.json','ur3e_real.yaml']:shutil.copy(ROOT/'config'/n,root/'config')
        (root/'config/a0_commissioning.yaml').write_text('hover_z_add_mm: 100\nworkspace_min_base_m: [-0.5,-0.6,0.05]\nworkspace_max_base_m: [0.5,0.1,0.5]\nmin_safe_tcp_z_m: 0.065\nexpected_tcp_offset_m_rad: [0,0,0.175,0,0,0]\n', encoding="utf-8")
        f=FixedCamera(root/'calibration_v7/board_session.json');f.observe(np.zeros((720,640,3),np.uint8),np.array([[100,100],[500,100],[100,550],[500,550]]),[.1]*4);f.freeze(True);f.data['profile_id']='p';f.save();f.invalidate()
        self.reg=BaseRegistration(root,f,'p');self.hover=RegistrationHover(self.reg)
        self.start=np.array([.1,-.3,.15,.010,-3.143,.001]);self.q=np.r_[self.start[:3],0,0,0]
        self.ctl=FakeControl();self.ctl.getTCPOffset=lambda:[0,0,.175,0,0,0]
        @contextmanager
        def connect(ip):yield self.ctl
        self.hover.receive=connect;self.hover.control=connect
    def prepare(self,p='P1'):
        with patch.object(motion,'state',return_value=(self.start,self.q,np.zeros(6))):return self.hover.prepare(p,100,True)
    def test_exact_raw_selected_p_before_binding(self):
        for p in ['P1','P2','P3','P4']:
            _,target,_=candidate(self.reg,p,100);raw=np.array(self.reg.dataset()['poses'][p]);raw[:3]/=1000;raw[2]+=.1;np.testing.assert_allclose(target,raw)
        self.assertFalse(self.reg.binding.exists())
    def test_prepare_while_occluded_no_binding_no_motion(self):
        result=self.prepare();self.assertFalse(result['motion_sent']);self.assertFalse(self.reg.binding.exists());self.assertEqual(self.ctl.moves,[])
    def test_changed_p_rejected(self):
        self.prepare();
        with self.assertRaises(ValueError):self.hover.run('P2',100,True,True)
        self.assertIsNone(self.hover.ticket);self.assertEqual(self.ctl.moves,[])
    def test_confirmation_required(self):
        self.prepare();
        with self.assertRaises(ValueError):self.hover.run('P1',100,True,False)
        self.assertFalse(self.ctl.moves)
    def test_changed_lock_rejected(self):
        self.prepare();self.reg.fixed.data['lock_id']='changed'
        with self.assertRaises(ValueError):self.hover.run('P1',100,True,True)
        self.assertFalse(self.ctl.moves)
    def test_run_never_binds(self):
        self.prepare();_,target,_=candidate(self.reg,'P1',100)
        with patch.object(motion,'state',return_value=(self.start,self.q,np.zeros(6))),patch.object(motion,'execute',return_value=target) as execute:
            d=self.hover.run('P1',100,True,True);execute.assert_called_once()
        self.assertTrue(d['reached']);self.assertFalse(d['binding_saved']);self.assertFalse(self.reg.binding.exists());self.assertIsNone(self.hover.ticket)
    def test_expired_plan(self):
        self.prepare();self.hover.ticket['expires']=0
        with self.assertRaises(ValueError):self.hover.run('P1',100,True,True)
        self.assertFalse(self.ctl.moves)
    def test_changed_start_rejected(self):
        self.prepare();changed=self.start.copy();changed[0]+=.02
        with patch.object(motion,'state',return_value=(changed,self.q,np.zeros(6))):
            with self.assertRaises(ValueError):self.hover.run('P1',100,True,True)
        self.assertFalse(self.ctl.moves)
    def test_no_setup_confirmation(self):
        with self.assertRaises(ValueError):self.hover.prepare('P1',100,False)
        self.assertFalse(self.ctl.moves)

    def test_auto_prepare_legacy_null(self):
        (self.hover.root/'config/a0_commissioning.yaml').write_text('hover_z_add_mm: 100\nworkspace_min_base_m: null\nworkspace_max_base_m: null\nmin_safe_tcp_z_m: null\nexpected_tcp_offset_m_rad: null\n', encoding="utf-8")
        self.assertTrue(self.hover.config_status()['fields_complete'])
        result=self.prepare()
        self.assertFalse(result['motion_sent'])
        self.assertEqual(self.ctl.moves,[])

    def test_direct_without_ticket_executes(self):
        _,target,_=candidate(self.reg,'P1',100)
        with patch.object(motion,'state',return_value=(self.start,self.q,np.zeros(6))),patch.object(motion,'execute',return_value=target) as execute:
            self.assertIsNone(self.hover.ticket)
            d=self.hover.run_direct('P1',100,True,True)
            execute.assert_called_once()
            self.assertEqual([name for name,_ in execute.call_args.args[4]],['A0_HOVER'])
        self.assertTrue(d['reached'])
        self.assertFalse(self.reg.binding.exists())
    def test_direct_ignores_expired_preview_ticket(self):
        self.prepare();self.hover.ticket['expires']=0
        _,target,_=candidate(self.reg,'P2',100)
        with patch.object(motion,'state',return_value=(self.start,self.q,np.zeros(6))),patch.object(motion,'execute',return_value=target) as execute:
            d=self.hover.run_direct('P2',100,True,True)
            execute.assert_called_once()
        self.assertEqual(d['candidate'],'P2')
    def test_direct_needs_confirmation(self):
        with self.assertRaises(ValueError):self.hover.run_direct('P1',100,True,False)
        self.assertEqual(self.ctl.moves,[])
        self.assertEqual(self.hover.phase,'confirmation')
    def test_direct_no_unreviewed_home_fallback(self):
        self.ctl.blocked=lambda p:True
        with patch.object(motion,'state',return_value=(self.start,self.q,np.zeros(6))),patch.object(motion,'execute') as execute:
            with self.assertRaises(motion.PlanRejected):self.hover.run_direct('P1',100,True,True)
            execute.assert_not_called()
        self.assertEqual(self.hover.phase,'screen_direct_path')
    def test_direct_rtde_execute_with_mock_feedback(self):
        _,target,_=candidate(self.reg,'P1',100)
        q2=np.r_[target[:3],0,0,0]
        stationary=(self.start,self.q,np.zeros(6))
        with patch.object(motion,'state',side_effect=[stationary]*3+[(target,q2,np.zeros(6))]*3),patch.object(motion.time,'sleep'):
            d=self.hover.run_direct('P1',100,True,True)
        self.assertTrue(d['reached']);self.assertEqual(len(self.ctl.moves),1)
        np.testing.assert_allclose(self.ctl.moves[0],target)

    def test_direct_with_different_tool_orientation(self):
        _,target,_=candidate(self.reg,'P1',100)
        self.start[3:]=[0.,-np.pi/2,0.]
        q2=np.r_[target[:3],0,0,0]
        stationary=(self.start,self.q,np.zeros(6))
        with patch.object(motion,'state',side_effect=[stationary]*3+[(target,q2,np.zeros(6))]*3),patch.object(motion.time,'sleep'):
            d=self.hover.run_direct('P1',100,True,True)
        self.assertTrue(d['reached']);self.assertEqual(len(self.ctl.moves),1)
        np.testing.assert_allclose(self.ctl.moves[0],target)

    def test_direct_start_outside_old_board_box(self):
        _,target,_=candidate(self.reg,'P1',100)
        for xyz in ([.30,-.3,.45],[.1,.05,.15],[.1,-.3,.035]):
            with self.subTest(xyz=xyz):
                start=self.start.copy(); start[:3]=xyz
                q=np.r_[start[:3],0,0,0]; q2=np.r_[target[:3],0,0,0]
                with patch.object(motion,'state',side_effect=[(start,q,np.zeros(6))]*3+[(target,q2,np.zeros(6))]*3),patch.object(motion.time,'sleep'):
                    d=self.hover.run_direct('P1',100,True,True)
                self.assertTrue(d['motion_accepted']); self.assertTrue(d['reached'])
    def test_direct_ignores_legacy_yaml_and_camera_lock(self):
        (self.hover.root/'config/a0_commissioning.yaml').write_text('not: [valid', encoding="utf-8")
        self.reg.fixed.data['lock_id']='changed'
        raw=np.array(self.reg.dataset()['poses']['P2']);raw[:3]/=1000;raw[2]+=.2
        with patch.object(motion,'state',return_value=(self.start,self.q,np.zeros(6))),patch.object(motion,'execute',return_value=raw):
            d=self.hover.run_direct('P2',200,True,True)
        np.testing.assert_allclose(d['target_m_rad'],raw)
    def test_direct_fault_logs_and_does_not_retry(self):
        self.ctl.getSafetyMode=lambda: 3
        self.ctl.getSafetyStatusBits=lambda: 4
        stationary=(self.start,self.q,np.zeros(6))
        with patch.object(motion,'state',side_effect=[stationary]*3+[RuntimeError('protective stop')]),patch.object(motion.time,'sleep'):
            with self.assertRaisesRegex(RuntimeError,'protective stop'):
                self.hover.run_direct('P1',100,True,True)
        self.assertEqual(len(self.ctl.moves),1);self.assertEqual(self.ctl.stops,1)
        self.assertTrue(self.hover.last_attempt['motion_accepted'])
        self.assertEqual(self.hover.last_attempt['robot_status']['safety_mode'],3)
        saved=json.loads((self.hover.directory/'candidate_error.json').read_text(encoding="utf-8"))
        self.assertEqual(saved['error'],'protective stop')
        self.assertEqual(saved['robot_status']['safety_status_bits'],4)
    def test_direct_controller_rejection_has_no_move(self):
        self.ctl.blocked=lambda p: True
        with patch.object(motion,'state',return_value=(self.start,self.q,np.zeros(6))):
            with self.assertRaises(motion.PlanRejected): self.hover.run_direct('P1',100,True,True)
        self.assertFalse(self.hover.last_attempt['motion_command_attempted'])
        self.assertFalse(self.ctl.moves)
    def test_speed_one_reaches_native_moveL(self):
        _,target,_=candidate(self.reg,'P1',100)
        q2=np.r_[target[:3],0,0,0]
        stationary=(self.start,self.q,np.zeros(6))
        from unittest.mock import Mock
        self.ctl.moveL=Mock(wraps=self.ctl.moveL)
        with patch.object(motion,'state',side_effect=[stationary]*3+[(target,q2,np.zeros(6))]*3),patch.object(motion.time,'sleep'):
            result=self.hover.run_direct('P1',100,True,True,1.0)
        self.assertEqual(self.ctl.moveL.call_args.args[1],1.0)
        self.assertEqual(result['speed_m_s'],1.0)
        self.assertEqual(self.ctl.moveL.call_args.args[2],motion.ACCEL)
    def test_post_motion_confirm_saves_90_even_when_occluded(self):
        _,target,_=candidate(self.reg,'P1',100)
        with patch.object(motion,'state',return_value=(self.start,self.q,np.zeros(6))),patch.object(motion,'execute',return_value=target):
            self.hover.run_direct('P1',100,True,True)
        self.assertFalse(self.reg.binding.exists())
        data,files=self.hover.confirm_reached('P1',100)
        self.assertEqual(data['mapping']['A0'],'P1')
        self.assertEqual(len(data['cells']),90)
        self.assertFalse(data['live_camera_check'])
        self.assertTrue(all(Path(f).exists() for f in files))
        self.assertIsNone(self.hover.last_reached)
    def test_post_motion_confirm_rejects_changed_candidate_and_lock(self):
        _,target,_=candidate(self.reg,'P1',100)
        with patch.object(motion,'state',return_value=(self.start,self.q,np.zeros(6))),patch.object(motion,'execute',return_value=target):
            self.hover.run_direct('P1',100,True,True)
        with self.assertRaises(ValueError): self.hover.confirm_reached('P2',100)
        self.reg.fixed.data['lock_id']='changed'
        with self.assertRaises(ValueError): self.hover.confirm_reached('P1',100)
        self.assertFalse(self.reg.binding.exists())
    def test_post_motion_confirm_not_available_after_failed_attempt(self):
        _,target,_=candidate(self.reg,'P1',100)
        with patch.object(motion,'state',return_value=(self.start,self.q,np.zeros(6))),patch.object(motion,'execute',return_value=target):
            self.hover.run_direct('P1',100,True,True)
        with self.assertRaises(ValueError): self.hover.run_direct('P1',100,False,False)
        with self.assertRaises(ValueError): self.hover.confirm_reached('P1',100)
        self.assertFalse(self.reg.binding.exists())
