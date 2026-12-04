import unittest
from pathlib import Path

from robot_controller.board_geometry import BoardGeometry
from robot_controller.ur3e_rtde_adapter import UR3eRTDEAdapter


class BoardGeometryTests(unittest.TestCase):
    def setUp(self):
        self.pose0 = [0.20, 0.20, 0.30, 3.14159, 0.0, 0.0]
        self.pose8 = [0.60, 0.20, 0.30, 3.14159, 0.0, 0.0]
        self.pose90 = [0.20, 0.65, 0.30, 3.14159, 0.0, 0.0]
        self.cal = {
            "p00_tcp_pose_m_rad": self.pose0,
            "p08_tcp_pose_m_rad": self.pose8,
            "p90_tcp_pose_m_rad": self.pose90,
        }

    def test_maps_all_board_cells_and_normal_offset(self):
        geometry = BoardGeometry.from_calibration(self.cal, normal_sign=1)
        pose = geometry.cell_pose(9, 8, 0.02)
        self.assertAlmostEqual(pose[0], 0.60, places=6)
        self.assertAlmostEqual(pose[1], 0.65, places=6)
        self.assertAlmostEqual(pose[2], 0.32, places=6)
        self.assertEqual(pose[3:], self.pose0[3:])

    def test_rejects_inconsistent_tcp_orientation(self):
        bad = dict(self.cal)
        bad["p90_tcp_pose_m_rad"] = [0.2, 0.65, 0.3, 2.8, 0, 0]
        with self.assertRaises(ValueError):
            BoardGeometry.from_calibration(bad)

    def test_rejects_out_of_range_cell(self):
        geometry = BoardGeometry.from_calibration(self.cal)
        with self.assertRaises(ValueError):
            geometry.cell_pose(10, 0)


class RobotSideValidationTests(unittest.TestCase):
    def valid_black_task(self):
        return {
            "humanSide": "r",
            "robotSide": "b",
            "side": "b",
            "piece": "b_n",
            "capturedPiece": None,
        }

    def test_robot_must_move_black_when_human_is_red(self):
        self.assertTrue(UR3eRTDEAdapter.validate_robot_task_sides(self.valid_black_task()))

    def test_rejects_red_source_piece_for_black_robot(self):
        command = self.valid_black_task()
        command["piece"] = "r_r"
        with self.assertRaisesRegex(ValueError, "quân nguồn không thuộc phe robot"):
            UR3eRTDEAdapter.validate_robot_task_sides(command)

    def test_rejects_wrong_robot_side(self):
        command = self.valid_black_task()
        command["side"] = "r"
        with self.assertRaisesRegex(ValueError, "side không khớp"):
            UR3eRTDEAdapter.validate_robot_task_sides(command)

    def test_capture_must_be_human_side(self):
        command = self.valid_black_task()
        command["capturedPiece"] = "b_p"
        with self.assertRaisesRegex(ValueError, "capturedPiece phải thuộc phe người chơi"):
            UR3eRTDEAdapter.validate_robot_task_sides(command)

    def test_capture_of_red_is_metadata_not_robot_source(self):
        command = self.valid_black_task()
        command["capturedPiece"] = "r_p"
        self.assertTrue(UR3eRTDEAdapter.validate_robot_task_sides(command))


class MotionOnlyReadinessTests(unittest.TestCase):
    def test_example_config_has_no_gripper_configuration(self):
        config_path = Path(__file__).resolve().parents[1] / "config" / "ur3e_real.example.yaml"
        adapter = UR3eRTDEAdapter(config_path)
        self.assertNotIn("gripper", adapter.cfg)
        self.assertNotIn("wiring", adapter.cfg)


    def test_gripper_driver_and_capture_bin_recorder_are_removed(self):
        root = Path(__file__).resolve().parents[1]
        self.assertFalse((root / "robot_controller" / "z_efg_r.py").exists())
        self.assertFalse((root / "robot_controller" / "record_pose.py").exists())
        adapter_source = (root / "robot_controller" / "ur3e_rtde_adapter.py").read_text(encoding="utf-8")
        self.assertNotIn("RTDEIOInterface", adapter_source)
        self.assertNotIn("setStandardDigitalOut", adapter_source)
        self.assertNotIn("setToolDigitalOut", adapter_source)

    def test_example_config_cannot_arm_and_exposes_motion_only_capabilities(self):
        config_path = Path(__file__).resolve().parents[1] / "config" / "ur3e_real.example.yaml"
        adapter = UR3eRTDEAdapter(config_path)
        result = adapter.readiness()
        self.assertFalse(result["ready"])
        self.assertIn("RTDE Receive", "; ".join(result["reasons"]))
        self.assertFalse(result["motion_enabled"])
        self.assertEqual(result["capabilities"], {
            "rtde_motion_control": True,
            "gripper_control": False,
            "pick_place": False,
        })


if __name__ == "__main__":
    unittest.main()
