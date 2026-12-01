"""
Step 8b -- run on the LAB PC, inside the docker container, with the frankapy control-PC server running.
Needs only numpy, frankapy and lab3_plan.json (made by ExportPlan.py on your laptop).

    python3 RunReal.py guide            # 1) hover over each slot: put the real blocks under the fingertips
    python3 RunReal.py dry              # 2) whole task with NO blocks on the table, gripper never closes
    python3 RunReal.py run              # 3) the real thing
    python3 RunReal.py run --pattern box --step     # one pattern, pause before every move

Always: a partner, a hand on the e-stop, and nobody inside the table edges.
Every motion is fa.goto_joints() to a joint configuration that was collision-checked and played in
MuJoCo; durations are the planned ones times --slow (default 2, i.e. half speed).
"""
import argparse
import json
import time

import numpy as np
from frankapy import FrankaArm

PLAN_FILE = "lab3_plan.json"
HOME_TOL = 0.05        # rad: the arm must start this close to the planned home configuration


class Robot:
    '''Thin wrapper around frankapy that remembers where the arm and gripper are'''

    def __init__(self, fa, slow, step, use_gripper):
        self.fa, self.slow, self.step, self.use_gripper = fa, slow, step, use_gripper
        self.q = np.array(fa.get_joints())
        self.gripper = None

    def set_gripper(self, state):
        if state == self.gripper:
            return
        if self.use_gripper:
            if state == "open":
                self.fa.open_gripper()
            else:
                self.fa.close_gripper()
        self.gripper = state

    def move(self, q, duration):
        q = np.array(q)
        if np.max(np.abs(q - self.q)) < 1e-4:
            time.sleep(duration)                # a planned hold (e.g. showing a finished pattern)
            return
        if self.step:
            input(f"  next move: max joint change {np.degrees(np.max(np.abs(q - self.q))):.0f} deg "
                  f"in {duration*self.slow:.1f} s -- Enter to go ")
        self.fa.goto_joints(q.tolist(), duration=max(duration*self.slow, 1.0))
        self.q = q

    def play(self, segments):
        '''Segments [q, "open"/"close", duration]: the gripper is switched before the motion'''
        for q, grip, duration in segments:
            self.set_gripper(grip)
            self.move(q, duration)


def go_home(robot, home):
    '''Start every mode from the planned home configuration'''
    err = np.max(np.abs(robot.q - home))
    if err > HOME_TOL:
        input(f"arm is {np.degrees(err):.0f} deg from the planned home -- Enter to move there slowly ")
        robot.fa.goto_joints(home.tolist(), duration=8.0)
        robot.q = home.copy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the exported Lab 3 plan on the real Franka.")
    parser.add_argument("mode", choices=["guide", "dry", "run"])
    parser.add_argument("--plan", default=PLAN_FILE)
    parser.add_argument("--slow", type=float, default=2.0, help="multiply every planned duration (>= 1)")
    parser.add_argument("--step", action="store_true", help="pause for Enter before every move")
    parser.add_argument("--pattern", help="run only this pattern (e.g. box); the blocks must already be "
                                          "arranged as the previous pattern leaves them")
    args = parser.parse_args()
    assert args.slow >= 1.0, "--slow below 1 would run faster than planned"

    plan = json.load(open(args.plan))
    home = np.array(plan["home"])
    print(f"plan from {plan['created']}; skipped as infeasible: {plan['skipped'] or 'none'}")

    fa = FrankaArm()
    robot = Robot(fa, args.slow, args.step, use_gripper=(args.mode != "dry"))
    go_home(robot, home)

    try:
        if args.mode == "guide":
            # Closed fingertips stop 5 mm above each point; you place a block under them
            for label, segments in plan["guide"]:
                robot.play(segments)
                if label != "(lift)" and label != "back to home":
                    input(f"\n>> {label}\n   Enter when done ")
            print("\nguide finished: all 8 blocks should now be in their slots")

        else:
            if args.mode == "dry":
                input("DRY RUN: remove ALL blocks from the table. The gripper will not move. Enter to start ")
            else:
                input("Blocks in their slots (run 'guide' first), gripper clear? Enter to start ")
                robot.set_gripper("open")
            for name, segments in plan["task"]:
                if args.pattern and name != args.pattern:
                    continue
                print(f"\n=== {name} ({len(segments)} moves) ===")
                t = time.time()
                robot.play(segments)
                print(f"=== {name} done in {time.time() - t:.0f} s ===")
            for name in plan["skipped"]:
                print(f"(skipped {name}: no feasible plan)")
    except KeyboardInterrupt:
        print("\ninterrupted -- the arm stops at the end of its current move")
    finally:
        robot.set_gripper("open")
