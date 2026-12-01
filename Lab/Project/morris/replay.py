"""Replay the winning 1 -> 8 move using the exported MuJoCo motion library."""
import argparse
from contextlib import nullcontext
import json

import numpy as np

from .game import Game
from .motion import DEFAULT_LIBRARY, initial_data, scene, sim, task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true", help="show real-time playback")
    parser.add_argument("--library", default=DEFAULT_LIBRARY)
    args = parser.parse_args()
    with open(args.library) as source:
        library = json.load(source)
    # The robot has the user's winning position from the terminal game.
    game = Game(turn="robot")
    for point in (1, 2, 7, 4, 9, 5):
        game = game.play((point,))
    pieces = {str(i): ("Red" if owner == "robot" else "Blue")
              for i, owner in enumerate(game.board, 1) if owner != "."}
    positions = {k: np.array(v) for k, v in library["positions"].items()}
    model = scene(positions, pieces)
    data = initial_data(model)
    motions = library["motions"]
    window = nullcontext()
    if args.view:
        from mujoco import viewer
        window = viewer.launch_passive(model, data)
    with window as view:
        if view is not None:
            view.cam.lookat[:] = [positions["5"][0], 0, .10]
            view.cam.distance, view.cam.azimuth, view.cam.elevation = 1.2, 180, -58
        for name in ("pick_1", "place_8"):
            if not sim.execute(model, data, motions[name], library["home"], v=view):
                return
        for point in pieces:
            dest = "8" if point == "1" else point
            body = data.body("piece_" + point)
            if (np.linalg.norm(body.xpos[:2] - positions[dest][:2]) > sim.PLACE_TOL
                    or abs(body.xpos[2] - positions[dest][2]) > sim.TIPPED_TOL
                    or body.xmat[8] < .99):
                raise SystemExit(f"Physical board mismatch at point {dest}")
        result = game.play((1, 8))
        print(result.diagram(), "Robot wins with 7–8–9.", sep="\n", flush=True)
        if view is not None:
            sim.hold(model, data, np.array(task.HOME), view)


if __name__ == "__main__":
    main()
