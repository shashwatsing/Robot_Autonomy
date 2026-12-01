"""Play a full game of touch-sensing Nine Holes in MuJoCo."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

import mujoco as mj
import numpy as np

from .game import Game, format_move, parse_move
from .gpt import choose_move, openai_request, plan_search
from .minimax import choose_move as minimax_move
from .motion import DEFAULT_LIBRARY, SLOTS, initial_data, scene, sim, task
from .perception import InconsistentMove, sense_move
from .touch import TouchProbe, UncertainReading, ViewerClosed

# Both players place all three pieces and move one. The second player wins.
DEMO = ((1,), (2,), (7,), (4,), (9,), (5,), (1, 3), (2, 6))


class SimBoard:
    """Physical pieces, including the three initially in each player's supply."""
    def __init__(self, library):
        self.positions = {k: np.array(v) for k, v in library["positions"].items()}
        self.human_supply = []
        for i, slot in enumerate(SLOTS, 1):
            human = f"human{i}"
            self.positions[human] = self.positions[slot] * [1, -1, 1]
            self.human_supply.append(human)
        self.colors = {**dict.fromkeys(SLOTS, "Red"), **dict.fromkeys(self.human_supply, "Blue")}
        self.model = scene(self.positions, self.colors)
        self.data = initial_data(self.model)
        self.locations = {name: name for name in self.colors}
        self.library = library

    def piece_for(self, game, move):
        if len(move) == 1:
            supply = SLOTS if game.turn == "robot" else self.human_supply
            source = supply[game.board.count(game.turn)]
        else:
            source = str(move[0])
        return next(piece for piece, loc in self.locations.items() if loc == source)

    def move_human(self, game, move):
        piece = self.piece_for(game, move)
        dest = str(move[-1])
        joint = self.model.body_jntadr[self.model.body("piece_" + piece).id]
        q, v = self.model.jnt_qposadr[joint], self.model.jnt_dofadr[joint]
        self.data.qpos[q:q+7] = [*self.positions[dest], 1, 0, 0, 0]
        self.data.qvel[v:v+6] = 0
        mj.mj_forward(self.model, self.data)
        self.locations[piece] = dest

    def move_robot(self, game, move, probe):
        piece = self.piece_for(game, move)
        source, dest = self.locations[piece], str(move[-1])
        motions = self.library["motions"]
        for attempt in range(2):
            probe.travel(motions["pick_" + source])
            width = sum(self.data.joint(n).qpos[0] for n in ("finger_joint1", "finger_joint2"))
            if .032 < width < .048:
                break
            if attempt:
                raise RuntimeError(f"Missed grasp at {source} twice (width {width*1000:.1f} mm).")
            print(f"Missed grasp at {source}. Retrying.", flush=True)
        probe.travel(motions["place_" + dest])
        self.locations[piece] = dest

    def validate(self, game):
        """Independent simulation check after committing a turn, never input to the probe."""
        board = ["."] * 9
        for name, loc in self.locations.items():
            body = self.data.body("piece_" + name)
            delta = body.xpos - self.positions[loc]
            if (np.linalg.norm(delta[:2]) > sim.PLACE_TOL or abs(delta[2]) > sim.TIPPED_TOL
                    or body.xmat[8] < .99):
                raise RuntimeError(f"Physical piece {name} is misplaced or tipped at {loc} "
                                   f"(horizontal offset {1000*np.linalg.norm(delta[:2]):.1f} mm).")
            if loc.isdigit():
                board[int(loc)-1] = "human" if self.colors[name] == "Blue" else "robot"
        if tuple(board) != game.board:
            raise RuntimeError("Physical board disagrees with the inferred board.")


def typed_move(game):
    hint = "point" if game.phase == "placement" else "from to"
    while True:
        try:
            return parse_move(input(f"{game.turn.capitalize()} {hint}> "), game)
        except ValueError as exc:
            print(exc)


def play(board, first, human_player, robot_player, record, verify=False, view=None, search_planner=None):
    game = Game(turn=first)
    probe = TouchProbe(board.model, board.data, board.library, view)
    board.validate(game)
    record(event="start", first=first)
    print("R = Franka (red), H = human (blue). Empty points show their numbers.", flush=True)
    print(game.diagram(), flush=True)
    while not game.outcome:
        start = monotonic()
        phase, player = game.phase, game.turn
        print(f"\n{player.capitalize()} turn ({phase})", flush=True)
        num_pokes = 0
        def read(point):
            nonlocal num_pokes
            num_pokes += 1
            occupied = probe(point)
            sample = probe.readings[-1]
            print(f"  Probe {point}: {'BLOCK' if occupied else 'NO BLOCK'}", flush=True)
            record(event="probe", point=point, occupied=occupied, peak_torque_nm=sample.peak_torque_nm)
            return occupied

        if player == "human":
            board.move_human(game, human_player(game))
            if view is not None:
                view.sync()
            order = search_planner(game) if search_planner else ()
            if order:
                record(event="search_plan", order=order)
            try:
                move = sense_move(game, read, verify=verify, order=order, confirm_destination=True)
            except (InconsistentMove, UncertainReading) as exc:
                record(event="rescan", reason=str(exc))
                move = sense_move(game, read, verify=True, order=order, confirm_destination=True)
            print(f"Human move identified: {format_move(move)}.", flush=True)
        else:
            move = robot_player(game)
            if move not in game.legal_moves():
                raise ValueError(f"Illegal robot move: {move}")
            print("Franka plays", format_move(move), flush=True)
            board.move_robot(game, move, probe)
        game = game.play(move)
        board.validate(game)
        record(event="move", player=player, phase=phase, move=move, board=game.board,
               pokes=num_pokes, elapsed_s=monotonic()-start)
        print(game.diagram(), flush=True)
    record(event="end", outcome=game.outcome, slides=game.slides)
    print(f"Result: {game.outcome}", flush=True)
    return game


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="watch a scripted game including movement")
    mode.add_argument("--local", action="store_true", help="type both players' moves")
    mode.add_argument("--minimax", action="store_true", help="type your moves and play against offline minimax")
    parser.add_argument("--first", choices=("human", "robot"), default="human")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL"))
    parser.add_argument("--log", type=Path, default=Path("morris_sim_games.jsonl"))
    parser.add_argument("--verify", action="store_true", help="also audit human moves with a separate full-board scan")
    parser.add_argument("--view", action="store_true", help="open the MuJoCo viewer")
    args = parser.parse_args()
    human = robot = typed_move
    search_planner = None
    mode_name = "local" if args.local else "gpt"
    if args.demo:
        mode_name = "demo"
        moves = iter(DEMO)
        def scripted(game):
            return parse_move(format_move(next(moves)), game)
        human = robot = scripted
    elif args.minimax:
        mode_name = "minimax"
        robot = minimax_move
    elif not args.local:
        if not args.model or not os.getenv("OPENAI_API_KEY"):
            parser.error("GPT play requires OPENAI_API_KEY and --model or OPENAI_MODEL. Use --demo for offline play.")
        try:
            request = openai_request(args.model)
        except ModuleNotFoundError:
            parser.error("Install openai in your mujoco environment to enable GPT play.")
        def search_planner(game):
            return plan_search(game, request, record)

        def robot(game):
            return choose_move(game, request, record)

    library = json.loads(DEFAULT_LIBRARY.read_text())
    board = SimBoard(library)
    game_id = uuid4().hex
    with args.log.open("a", encoding="utf-8") as log:
        def record(**event):
            print(json.dumps(dict(game_id=game_id, mode=mode_name,
                                  model=args.model if mode_name == "gpt" else None,
                                  time=datetime.now(timezone.utc).isoformat(), **event)), file=log, flush=True)

        window = nullcontext()
        if args.view:
            from mujoco import viewer
            window = viewer.launch_passive(board.model, board.data)
        with window as view:
            if view is not None:
                view.cam.lookat[:] = [board.positions["5"][0], 0, .10]
                view.cam.distance, view.cam.azimuth, view.cam.elevation = 1.3, 180, -58
                view.sync()
            try:
                play(board, args.first, human, robot, record, args.verify, view, search_planner)
            except (EOFError, ViewerClosed, KeyboardInterrupt):
                record(event="stopped")
                print("Game stopped.")
                return
            except (RuntimeError, InconsistentMove) as exc:
                record(event="error", reason=str(exc))
                raise SystemExit(str(exc))
            if view is not None:
                sim.hold(board.model, board.data, np.array(task.HOME), view)


if __name__ == "__main__":
    main()
