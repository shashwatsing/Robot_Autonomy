import unittest
from dataclasses import replace
from unittest.mock import Mock

from morris.game import Game, parse_move
from morris.gpt import choose_move


def placed(*points, first="human"):
    game = Game(turn=first)
    for point in points:
        game = game.play((point,))
    return game


class RulesTests(unittest.TestCase):
    def test_all_opening_points_and_alternating_players(self):
        for first in ("robot", "human"):
            with self.subTest(first=first):
                game = Game(turn=first)
                self.assertEqual(game.legal_moves(), tuple((i,) for i in range(1, 10)))
                after = game.play(parse_move("5", game))
                self.assertEqual(first, after.board[4])
                self.assertNotEqual(first, after.turn)
                self.assertNotIn((5,), after.legal_moves())

    def test_all_eight_winning_lines(self):
        for line in ((1,2,3), (4,5,6), (7,8,9), (1,4,7), (2,5,8),
                     (3,6,9), (1,5,9), (3,5,7)):
            with self.subTest(line=line):
                other = sorted(set(range(1, 10)) - set(line))
                game = placed(line[0], other[0], line[1], other[1], line[2])
                self.assertEqual("human", game.outcome)
                self.assertEqual((), game.legal_moves())

    def test_transition_and_slides(self):
        game = placed(1, 2, 5, 3, 6, 7)
        self.assertEqual("movement", game.phase)
        self.assertEqual({(i, j) for i in (1, 5, 6) for j in (4, 8, 9)}, set(game.legal_moves()))
        for illegal in ((4,), (2, 4), (4, 8), (6, 5), (1, 2)):
            with self.assertRaises(ValueError):
                game.play(illegal)
        after = game.play((5, 9))
        self.assertEqual(".", after.board[4])
        self.assertEqual("human", after.board[8])
        self.assertEqual(1, after.slides)

    def test_twelfth_slide_draw(self):
        game = placed(1, 2, 5, 3, 6, 7)
        for move in [(5,4), (7,8), (4,5), (8,7)] * 3:
            self.assertIsNone(game.outcome)
            game = game.play(move)
        self.assertEqual(12, game.slides)
        self.assertEqual("draw", game.outcome)
        self.assertEqual((), game.legal_moves())

    def test_winning_slide_at_cap(self):
        game = replace(placed(1, 2, 5, 3, 6, 7), slides=11)
        # Move 6 to 9 to complete the 1–5–9 diagonal.
        self.assertEqual("human", game.play((6, 9)).outcome)

    def test_move_from_one_to_eight_wins_bottom_row(self):
        game = placed(1, 2, 7, 4, 9, 5)
        after = game.play(parse_move("1 8", game))
        self.assertEqual(".", after.board[0])
        self.assertEqual(("human",) * 3, after.board[6:])
        self.assertEqual("human", after.outcome)

    def test_move_parser_rejects_illegal_moves_and_prose(self):
        game = placed(1, 2, 5, 3, 6, 7)
        for answer in ("", "5", "1 2", "slide 5 4", "5 4 8"):
            with self.assertRaises(ValueError):
                parse_move(answer, game)
        self.assertEqual((5,4), parse_move(" 5 4\n", game))


class GPTTests(unittest.TestCase):
    def test_retry_feedback_then_legal_move(self):
        request = Mock(side_effect=["choose corner", "1 2", "5"])
        log = Mock()
        move = choose_move(Game(turn="robot"), request, log)
        self.assertEqual((5,), move)
        self.assertIn("not a legal", request.call_args.args[0][-1]["content"])
        self.assertEqual(["invalid", "invalid", "accepted"],
                         [call.kwargs["event"] for call in log.call_args_list])

    def test_three_retries_then_random_legal_slide(self):
        game = placed(1, 2, 5, 3, 6, 7, first="robot")
        request, log = Mock(return_value="1 2"), Mock()
        self.assertIn(choose_move(game, request, log), game.legal_moves())
        self.assertEqual(4, request.call_count)
        self.assertEqual("random_fallback", log.call_args.kwargs["event"])

    def test_full_game_against_scripted_replies(self):
        game = Game(turn="robot")
        request, log = Mock(side_effect=["1", "5", "6", "6 9"]), Mock()
        human = iter([(2,), (3,), (7,)])
        while not game.outcome:
            move = choose_move(game, request, log) if game.turn == "robot" else next(human)
            game = game.play(move)
        self.assertEqual("robot", game.outcome)
        self.assertEqual(1, game.slides)
