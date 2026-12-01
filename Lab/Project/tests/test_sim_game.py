"""The same six physical pieces must survive repeated transfers in one game."""
import contextlib
import importlib.util
import io
import itertools
import json
import unittest


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "requires the Lab 3 MuJoCo environment")
class SimGameTests(unittest.TestCase):
    def test_repeated_transfers_end_in_draw(self):
        from morris.motion import DEFAULT_LIBRARY
        from morris.sim_game import SimBoard, play

        board = SimBoard(json.loads(DEFAULT_LIBRARY.read_text()))
        human = itertools.chain([(2,), (3,), (7,)], [(7, 8), (8, 7)] * 3)
        robot = itertools.chain([(1,), (5,), (6,)], [(5, 4), (4, 5)] * 3)
        events = []
        with contextlib.redirect_stdout(io.StringIO()):
            game = play(board, "robot", lambda game: next(human), lambda game: next(robot),
                        lambda **event: events.append(event))
        self.assertEqual((game.outcome, game.slides), ("draw", 12))
        human_turns = [e for e in events if e["event"] == "move" and e["player"] == "human"]
        self.assertEqual(len(human_turns), 9)
        self.assertTrue(all(e["pokes"] > 0 for e in human_turns))
        robot_turns = [e for e in events if e["event"] == "move" and e["player"] == "robot"]
        self.assertTrue(all(e["pokes"] == 0 for e in robot_turns))
        self.assertEqual(human_turns[0]["board"][1], "human")
        self.assertEqual(human_turns[3]["board"][6:8], (".", "human"))
