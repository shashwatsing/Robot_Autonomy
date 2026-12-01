import unittest

from morris.game import MAX_SLIDES, Game
from morris.minimax import choose_move


class MinimaxTests(unittest.TestCase):
    def test_blocks_human_row_during_placement(self):
        game = Game().play((1,)).play((5,)).play((2,))
        self.assertEqual(choose_move(game), (3,))

    def test_takes_winning_slide_on_last_turn(self):
        game = Game(("robot", "robot", ".", "human", "human", ".",
                     "robot", ".", "human"), turn="robot", slides=MAX_SLIDES - 1)
        self.assertEqual(choose_move(game), (7, 3))

    def test_perfect_self_play_draws(self):
        game = Game()
        while not game.outcome:
            game = game.play(choose_move(game))
        self.assertEqual((game.outcome, game.slides), ("draw", MAX_SLIDES))
