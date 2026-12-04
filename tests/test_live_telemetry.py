import unittest
from unittest.mock import patch
from robot_controller.live_telemetry import LiveTelemetry
from robot_controller.adaptive_board_test import AdaptiveBoardTest, LINEAR_CHOICES, JOINT_CHOICES
class Fake:
    def __init__(self):self.closed=False;self.ts=1
    def isConnected(self):return not self.closed
    def getTimestamp(self):return self.ts
    def getActualTCPPose(self):return [0,0,.10675,0,0,0]
    def getActualTCPSpeed(self):return [.03,.04,0,0,0,0]
    def getSpeedScaling(self):return .4
    def getRobotMode(self):return 7
    def getSafetyMode(self):return 1
    def disconnect(self):self.closed=True
class LiveTest(unittest.TestCase):
    def test_values_and_connection_reuse(self):
        f=Fake();calls=[];t=LiveTelemetry(lambda ip:(calls.append(ip),f)[1]);self.assertEqual(t.read(False,'ip',6.75)[:4],(None,)*4)
        self.assertEqual(t.read(True,'ip',6.75)[:4],(106.75,100.,.05,40.));f.ts=2;t.read(True,'ip',6.75);self.assertEqual(calls,['ip']);t.read(False,'ip',6.75);self.assertTrue(f.closed)
    def test_stale(self):
        f=Fake();t=LiveTelemetry(lambda ip:f)
        with patch('robot_controller.live_telemetry.time.monotonic',return_value=10):t.read(True,'ip',6.75)
        with patch('robot_controller.live_telemetry.time.monotonic',return_value=13):self.assertEqual(t.read(True,'ip',6.75)[:4],(None,)*4)
        self.assertTrue(f.closed)
    def test_high_speed_execution_denied_even_with_token(self):
        b=object.__new__(AdaptiveBoardTest);b.pending=('t',None,{},None,None,1.,False,'A0',None,None,None,None,3.14);b.last=None
        self.assertFalse(b.execute_reviewed('t',True)['motion_command_attempted']);self.assertIsNone(b.pending)

    def test_max_choices_are_explicit_preview(self):
        self.assertEqual(LINEAR_CHOICES[-1][1],3.)
        self.assertEqual(JOINT_CHOICES[-1][1],3.14)
        self.assertIn("Max",LINEAR_CHOICES[-1][0])
        self.assertIn("chỉ xem trước",JOINT_CHOICES[-1][0])
