import unittest
from unittest.mock import Mock

from morris.game import Game
from morris.gpt import choose_move, plan_search
from morris.perception import InconsistentMove, sense_move


class SearchPlannerTests(unittest.TestCase):
    def test_touch_result_committed_before_move_planning(self):
        game = Game()
        request = Mock(side_effect=["4 8 2 3 1 5 6 7 9", "5"])
        log = Mock()
        order = plan_search(game, request, log)
        probe = Mock(side_effect=lambda point: point == 8)
        detected = sense_move(game, probe, order=order, confirm_destination=True)
        self.assertEqual([c.args[0] for c in probe.call_args_list], [4, 8])
        self.assertEqual(detected, (8,))
        self.assertEqual(choose_move(game.play(detected), request, log), (5,))
        self.assertIn("7 8 9", request.call_args_list[0].args[0][0]["content"])
        self.assertIn("7 H 9", request.call_args_list[1].args[0][0]["content"])

    def test_missing_block_cannot_be_committed_by_elimination(self):
        with self.assertRaises(InconsistentMove):
            sense_move(Game(), lambda point: False, confirm_destination=True)

    def test_bad_search_order_falls_back_to_all_candidates(self):
        game = Game().play((4,)).play((5,))
        order = plan_search(game, Mock(return_value="4 4"), Mock())
        self.assertEqual(order, (1, 2, 3, 6, 7, 8, 9))
