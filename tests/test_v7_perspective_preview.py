"""Regression test for preview/calibration separation, no hardware/model required."""
import ast
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock
import cv2
import numpy as np
from core.helper_4_kpt import extract_chessboard
from vision.a0_focus import highlight_a0
from vision.fixed_camera import FixedCamera, CORNERS, CELLS, grid_pixels, matrix

class PerspectivePreviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.fixed = FixedCamera(Path(tmp.name)/'session.json', min_score=.30, stable_frames=20)
        self.frame = np.zeros((600,800,3),np.uint8)
        self.corners = np.array([[580,70],[580,520],[180,70],[180,520]],float)
        self.detector = Mock()
        self.detector.extract_chessboard_and_classifier_layout.side_effect = lambda im,p: (extract_chessboard(im,p)[0], '', [])
        self.publisher = Mock(); self.publisher.status_text.return_value = 'mock'
        self.stabilizer = Mock(); self.stabilizer.observe.return_value = None
        env = dict(globals(), fixed=self.fixed, detector=self.detector, publisher=self.publisher, stabilizer=self.stabilizer, intrinsics=None, parse_detector_output=lambda _:([['.']*9 for _ in range(10)],[[None]*9 for _ in range(10)]), LABEL_TO_CHINESE={'.':'empty'}, board_html=lambda _: '<table></table>')
        module = ast.parse((Path(__file__).resolve().parents[1]/'app.py').read_text(encoding='utf-8'))
        module.body = [n for n in module.body if isinstance(n,ast.FunctionDef) and n.name == '_detect_frame']
        exec(compile(module,'app.py','exec'),env)
        self.run_frame=env['_detect_frame']
    def lock(self):
        for _ in range(20):
            self.fixed.observe(self.frame,self.corners,[.33]*4)
        self.fixed.freeze(True)
    def test_preview_collects_but_blocks_game_until_lock(self):
        self.detector.pred_keypoints.return_value=(self.corners,[.330,.334,.326,.322])
        out=self.run_frame(self.frame,True)
        self.assertEqual(out[1].shape,(500,450,3)); self.assertEqual(len(out[2]),10)
        self.assertIn('PREVIEW ONLY',out[4]); self.assertIn('Chỉ xem trước',out[3])
        self.publisher.publish.assert_not_called(); self.stabilizer.observe.assert_not_called()
        self.assertEqual(len(self.fixed.frames),1)
        self.fixed.freeze(True)
        self.assertEqual(len(self.fixed.cell_table()),90)
    def test_lock_required_even_high_scores(self):
        self.detector.pred_keypoints.return_value=(self.corners,[.40]*4)
        self.run_frame(self.frame,True)
        self.stabilizer.observe.assert_not_called()
        self.lock(); out=self.run_frame(self.frame,True)
        self.assertIn('LOCK OK',out[4]); self.stabilizer.observe.assert_called_once()
    def test_fixed_warp_and_classifier_with_jitter(self):
        self.lock()
        self.frame=np.random.default_rng(5).integers(0,256,self.frame.shape,dtype=np.uint8)
        self.detector.pred_keypoints.return_value=(self.corners+1,[.33]*4)
        a=self.run_frame(self.frame,False)
        self.detector.pred_keypoints.return_value=(self.corners-2,[.33]*4)
        b=self.run_frame(self.frame,False)
        self.assertTrue(np.array_equal(a[1],b[1]))
        for call in self.detector.extract_chessboard_and_classifier_layout.call_args_list:
            np.testing.assert_array_equal(call.args[1],self.corners)
        np.testing.assert_allclose(grid_pixels(self.fixed.locked()),grid_pixels(matrix(self.corners,self.frame.shape)))
    def test_drift_keeps_fixed_preview_but_blocks_game_and_base(self):
        self.lock()
        self.detector.pred_keypoints.return_value=(self.corners+12,[.33]*4)
        out=self.run_frame(self.frame,True)
        self.assertIn('LOCK WARNING',out[4]); self.assertIsNotNone(out[1])
        np.testing.assert_array_equal(self.detector.extract_chessboard_and_classifier_layout.call_args.args[1],self.corners)
        self.stabilizer.observe.assert_not_called()
        with self.assertRaises(ValueError): self.fixed.cell_table()
    def test_low_score_after_lock_does_not_block_base(self):
        self.lock(); self.detector.pred_keypoints.return_value=(self.corners,[.1]*4)
        out=self.run_frame(self.frame,True)
        self.assertIn('LOCK OK',out[4]); self.assertIsNotNone(out[1])
        self.stabilizer.observe.assert_called_once()
        self.assertEqual(len(self.fixed.cell_table()),90)
    def test_very_low_score_can_lock(self):
        self.detector.pred_keypoints.return_value=(self.corners,[.1974,.1341,.1643,.1671])
        out=self.run_frame(self.frame,True)
        self.assertIsNotNone(out[1]); self.publisher.publish.assert_not_called()
        self.fixed.freeze(True)
        self.assertEqual(len(self.fixed.cell_table()),90)
    def test_classifier_failure_keeps_perspective(self):
        self.detector.pred_keypoints.return_value=(self.corners,[.40]*4)
        self.detector.extract_chessboard_and_classifier_layout.side_effect=RuntimeError('classifier failure')
        out=self.run_frame(self.frame,True)
        self.assertEqual(out[1].shape,(500,450,3)); self.assertIn('classifier failure',out[4]); self.assertEqual(len(self.fixed.frames),1)
        self.fixed.freeze(True)
    def test_resolution_change_allows_preview_and_relock(self):
        self.lock(); self.detector.pred_keypoints.return_value=(self.corners,[.33]*4)
        out=self.run_frame(np.zeros((620,820,3),np.uint8),True)
        self.assertIn('bam khoa lai',out[4]); self.assertIsNotNone(out[1]); self.stabilizer.observe.assert_not_called()
        with self.assertRaises(ValueError): self.fixed.locked()
        self.fixed.freeze(True)
        self.assertEqual(self.fixed.data['image_wh'],[820,620])
        self.assertTrue(self.fixed.path.with_name('board_session_backup.json').exists())
        self.assertEqual(len(self.fixed.cell_table()),90)
    def test_lock_uses_latest_frame_without_waiting(self):
        for i in range(20): self.fixed.observe(self.frame,self.corners+(12 if i%2 else 0),[.33]*4)
        self.fixed.freeze(True)
        np.testing.assert_array_equal(self.fixed.data['corners'], self.corners+12)
    def test_bad_geometry_still_rejected(self):
        self.detector.pred_keypoints.return_value=(self.corners[[0,3,2,1]],[.1]*4)
        out=self.run_frame(self.frame,False)
        self.assertIsNone(out[1])
        with self.assertRaises(ValueError): self.fixed.freeze(True)
