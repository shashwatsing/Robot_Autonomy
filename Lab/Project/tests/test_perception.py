import unittest

from morris.game import Game
from morris.perception import InconsistentMove, sense_move


def before_movement():
    game = Game()
    for point in (1, 2, 7, 4, 9, 5):
        game = game.play((point,))
    return game


class PerceptionTests(unittest.TestCase):
    def test_every_legal_change_in_both_phases(self):
        for game in (Game(), before_movement()):
            for move in game.legal_moves():
                with self.subTest(phase=game.phase, move=move):
                    after = game.play(move)
                    visited = []

                    def probe(point):
                        visited.append(point)
                        return after.board[point-1] != "."

                    self.assertEqual(sense_move(game, probe), move)
                    self.assertEqual(len(visited), len(set(visited)))
                    limit = 4 if game.phase == "movement" else len(game.legal_moves()) - 1
                    self.assertLessEqual(len(visited), limit)

    def test_verification_rejects_missing_extra_and_unmoved_blocks(self):
        game = before_movement()
        original = {i for i, p in enumerate(game.board, 1) if p != "."}
        for observed in (original, original | {8}, original - {1}, (original - {2}) | {8}):
            with self.subTest(observed=observed):
                with self.assertRaises(InconsistentMove):
                    sense_move(game, observed.__contains__, verify=True)

    def test_verification_reads_each_point_once(self):
        game = Game()
        visited = []

        def probe(point):
            visited.append(point)
            return point == 9

        self.assertEqual(sense_move(game, probe, verify=True), (9,))
        self.assertCountEqual(visited, range(1, 10))
