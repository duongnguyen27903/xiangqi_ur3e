import unittest

from vision.temporal_stabilizer import TemporalBoardStabilizer, UNKNOWN


class TemporalBoardStabilizerTests(unittest.TestCase):
    def setUp(self):
        self.board = [[None for _ in range(9)] for _ in range(10)]
        self.board[0][0] = "b_r"
        self.board[9][8] = "r_r"
        self.stabilizer = TemporalBoardStabilizer(
            window_size=7, min_votes=4, min_ratio=0.55,
            min_known_cells=72, republish_seconds=4.0,
        )

    def test_initial_state_stabilizes(self):
        result = None
        for i in range(4):
            result = self.stabilizer.observe(self.board, now=float(i))
        self.assertIsNotNone(result)
        self.assertEqual(result["known_cells"], 90)
        self.assertEqual(result["board"], self.board)
        self.assertEqual(result["sequence"], 1)

    def test_cell_flicker_is_outvoted(self):
        for i in range(4):
            self.stabilizer.observe(self.board, now=float(i))
        noisy = [row[:] for row in self.board]
        noisy[0][0] = "b_n"
        result = self.stabilizer.observe(noisy, now=4.1)
        self.assertIsNone(result)  # Same consensus is rate-limited.
        result = self.stabilizer.observe(self.board, now=4.2)
        self.assertIsNone(result)

    def test_move_is_published_after_cellwise_majority(self):
        for i in range(4):
            self.stabilizer.observe(self.board, now=float(i))
        moved = [row[:] for row in self.board]
        moved[9][8] = None
        moved[8][8] = "r_r"
        result = None
        for i in range(4):
            result = self.stabilizer.observe(moved, now=5.0 + i)
        self.assertIsNotNone(result)
        self.assertEqual(result["board"], moved)

    def test_persistent_occlusion_is_marked_unknown_not_filled(self):
        occluded = [row[:] for row in self.board]
        occluded[4][4] = UNKNOWN
        result = None
        for i in range(4):
            result = self.stabilizer.observe(occluded, now=float(i))
        self.assertIsNotNone(result)
        self.assertEqual(result["board"][4][4], UNKNOWN)
        self.assertEqual(result["known_cells"], 89)


if __name__ == "__main__":
    unittest.main()
