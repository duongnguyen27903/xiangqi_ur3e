import unittest
from unittest.mock import Mock
from robot_controller.gripper_session import GripperSession
from susgrip_control import GripperController
from susgrip_control.controller import SimBus

class GripperSessionTests(unittest.TestCase):
    def setUp(self):
        self.bus=SimBus()
        self.stationary=Mock()
        self.s=GripperSession(self.stationary,lambda **kw:GripperController(**kw,transport_factory=lambda *a,**k:self.bus))
    def tearDown(self):self.s.close()
    def connect(self):return self.s.connect('hardware','COM3',2,115200)
    def test_connect_read_only(self):
        r=self.connect();self.assertEqual(self.bus.writes,[]);self.assertEqual(r['limits_mm'],[1,130]);self.assertTrue(self.s.blocks_arm())
    def test_no_confirmation_no_write(self):
        self.connect()
        with self.assertRaises(RuntimeError):self.s.move(60,confirmed=False)
        self.assertEqual(self.bus.writes,[])
    def test_game_publish_no_write(self):
        self.connect()
        with self.assertRaises(RuntimeError):self.s.move(60,confirmed=True,publishing=True)
        self.assertEqual(self.bus.writes,[])
    def test_stationary_required(self):
        self.connect();self.stationary.side_effect=RuntimeError('moving')
        with self.assertRaises(RuntimeError):self.s.move(60,confirmed=True)
        self.assertEqual(self.bus.writes,[])
    def test_position_only(self):
        self.connect();r=self.s.move(60,confirmed=True)
        self.assertEqual(self.bus.writes,[(6,1,60)]);self.assertEqual(r['outcome'],'reached');self.assertFalse(r['grasp_verified'])
    def test_optional_params(self):
        self.connect();self.s.move(30,confirmed=True,speed=10,force=10)
        self.assertEqual(self.bus.writes,[(6,2,10),(6,4,10),(6,1,30)])
    def test_fault_no_write(self):
        self.connect();self.bus.r[4]=2
        with self.assertRaises(RuntimeError):self.s.move(60,confirmed=True)
        self.assertEqual(self.bus.writes,[])
    def test_moving_no_write(self):
        self.connect();self.bus.r[5]=1
        with self.assertRaises(RuntimeError):self.s.move(60,confirmed=True)
        self.assertEqual(self.bus.writes,[])
    def test_disconnect_requires_empty(self):
        self.connect()
        with self.assertRaises(RuntimeError):self.s.disconnect()
        self.assertTrue(self.s.blocks_arm());self.s.disconnect(True);self.assertFalse(self.s.blocks_arm());self.assertEqual(self.bus.writes,[])
    def test_uncertain_no_retry(self):
        self.connect();self.s.driver.wait_until_done=Mock(side_effect=TimeoutError('uncertain'))
        with self.assertRaises(TimeoutError):self.s.move(60,confirmed=True)
        with self.assertRaises(RuntimeError):self.s.move(30,confirmed=True)
        self.assertTrue(self.s.blocks_arm());self.assertEqual(self.bus.writes,[(6,1,60)])
        self.bus.r[5]=1
        with self.assertRaises(RuntimeError):self.s.disconnect(True)
    def test_simulation(self):
        self.s.connect('simulation','COM3',2,115200);r=self.s.move(30,confirmed=False)
        self.assertEqual(r['status']['position_mm'],30);self.assertFalse(self.s.blocks_arm());self.stationary.assert_not_called();self.assertEqual(self.bus.writes,[])
    def test_no_double_connection(self):
        self.connect()
        with self.assertRaises(RuntimeError):self.connect()
        self.assertEqual(self.bus.writes,[])
