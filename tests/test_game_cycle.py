import copy
import unittest
from unittest.mock import Mock
from robot_controller.game_cycle import decode_move, execute_game_move


class GameCycleTests(unittest.TestCase):
    def setUp(self):
        self.board = [[None]*9 for _ in range(10)]
        self.board[4][4] = 'r_p'
        expected = copy.deepcopy(self.board)
        expected[4][4], expected[4][5] = None, 'r_p'
        self.cmd = dict(type='ROBOT_EXECUTE_MOVE', taskId='t1', revision=3,
                        side='r', robotSide='r', humanSide='b', piece='r_p',
                        capturedPiece=None, operation='PICK_AND_PLACE',
                        expectedBoard=expected)
        self.cmd.update({'from': {'r':4,'c':4}, 'to': {'r':4,'c':5}})
        self.cycle = Mock()

    def test_mapping_and_no_board_mutation(self):
        old = copy.deepcopy(self.board)
        self.assertEqual(decode_move(self.cmd, self.board, 3), ('E4','E5'))
        self.assertEqual(self.board, old)

    def test_calls_same_executor_and_no_false_success(self):
        self.cycle.run.return_value = {'status':'blocked','completed':False}
        result = execute_game_move(self.cycle,self.cmd,self.board,3,confirmed=True)
        self.assertFalse(result['success'])
        self.cycle.run.assert_called_once_with('E4','E5',confirmed=True,publishing=False)

    def test_only_complete_home_is_success(self):
        for report, expected in [({'status':'stopped','completed':True,'home_reached':True},False),
                                 ({'status':'complete','completed':True,'home_reached':False},False),
                                 ({'status':'complete','completed':True,'home_reached':True},True)]:
            self.cycle.run.return_value=report
            self.assertEqual(execute_game_move(self.cycle,self.cmd,self.board,3,confirmed=True)['success'],expected)

    def test_capture_rejected_before_executor(self):
        self.cmd['capturedPiece']='b_p'
        with self.assertRaises(ValueError): execute_game_move(self.cycle,self.cmd,self.board,3,confirmed=True)
        self.cycle.run.assert_not_called()

    def test_stale_revision(self):
        with self.assertRaises(ValueError): decode_move(self.cmd,self.board,4)

    def test_wrong_board_or_piece(self):
        self.board[4][5]='b_p'
        with self.assertRaises(ValueError): decode_move(self.cmd,self.board,3)
        self.board[4][5]=None; self.board[4][4]='b_p'
        with self.assertRaises(ValueError): decode_move(self.cmd,self.board,3)

    def test_unknown_and_wrong_expected(self):
        self.board[0][0]='UNKNOWN'
        with self.assertRaises(ValueError): decode_move(self.cmd,self.board,3)
        self.board[0][0]=None; self.cmd['expectedBoard'][4][5]=None
        with self.assertRaises(ValueError): decode_move(self.cmd,self.board,3)

    def test_invalid_position(self):
        for value in (True,-1,10,4.5):
            self.cmd['from']['r']=value
            with self.assertRaises(ValueError): decode_move(self.cmd,self.board,3)
