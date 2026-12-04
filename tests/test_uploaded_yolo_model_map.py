import unittest
from vision.yolo_detector import PieceDetection, MODEL_CLASS_TO_PIECE_CODE


class TestUploadedYoloClassMap(unittest.TestCase):
    def test_all_14_piece_classes_have_engine_codes(self):
        self.assertEqual(len(MODEL_CLASS_TO_PIECE_CODE), 14)
        self.assertEqual(MODEL_CLASS_TO_PIECE_CODE["red_general"], "r_k")
        self.assertEqual(MODEL_CLASS_TO_PIECE_CODE["black_general"], "b_k")
        self.assertEqual(MODEL_CLASS_TO_PIECE_CODE["red_pawn"], "r_p")
        self.assertEqual(MODEL_CLASS_TO_PIECE_CODE["black_pawn"], "b_p")

    def test_chessboard_is_not_a_piece(self):
        detection = PieceDetection("chessboard", 0.99, (0, 0, 100, 100), 7)
        self.assertIsNone(detection.piece_code)

    def test_center_and_piece_code(self):
        detection = PieceDetection("red_general", 0.9, (10, 20, 30, 60), 12)
        self.assertEqual(detection.center_uv, (20.0, 40.0))
        self.assertEqual(detection.piece_code, "r_k")


if __name__ == "__main__":
    unittest.main()
