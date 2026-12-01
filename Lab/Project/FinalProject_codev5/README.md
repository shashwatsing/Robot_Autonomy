# 16-662 Final Project: Shifting Tic-Tac-Toe by Touch

The Franka plays **shifting tic-tac-toe** with blocks against a human. Each player has 3 blocks.
Players first take turns placing them; after that a turn is moving one of your own blocks to a free
cell. Three in a line wins. There is no camera: after the human's turn the robot **pokes** cells with
its closed fingertips to feel where the human's block went and which cell it left.

Built on the Lab 2 code (same IK, RRT-Connect, straight approach moves, joint-space commands).

## Files

| File | Role |
|---|---|
| `board.py` | Board geometry (cells, stack spot), poke heights, rules and game AI (depth-limited minimax). |
| `ttt_task.py` | Motion plans: poke a cell, pick a block (stack or cell) and place it on a cell. |
| `game.py` | Game loop shared by sim and robot: robot move, human move, sense by poking. |
| `sim_game.py` | MuJoCo simulation with a simulated human. Also `--check-all` (plans every move). |
| `poke_log.py`, `plot_pokes.py` | Record and plot the poke signal (joint torques, force, height). |
| `run_real.py` | Real robot (frankapy): game, `--mark`, `--test-poke`, `--dry-run`, `--step`. |
| `planner.py`, `task.py`, `scene.py`, `Franka.py`, `RobotUtil.py` | Lab 2 code (scene.py only gained `Q_HOME_RESET`). |

## Board layout

Cells are numbered as the **human** sees them (human stands opposite the robot):

```
              robot base
         7 | 8 | 9              cell pitch 8 cm, cell 5 at x = 0.51, y = 0 (robot frame)
        ---+---+---             cell 1 is at x = 0.59, y = -0.08; cell 9 at x = 0.43, y = +0.08
         4 | 5 | 6
        ---+---+---             robot's 3 blocks: ONE STACK at x = 0.42, y = -0.22
         1 | 2 | 3              (on the human's left, robot's right)
             human
```

Settings in `board.py`: `BOARD_CENTER`, `CELL`, `STACK_XY`; `ADJACENT_ONLY` (False: a block may move
to any free cell; True: only to a neighbouring cell); `SEARCH_DEPTH`; `MAX_TURNS`. After changing
geometry rerun `python sim_game.py --check-all`.

## How the robot finds the human's move

1. Poke the free cells, most likely human move first, until a poke stops on a block: that is where
   the block went.
2. In the moving phase, poke the human's three old cells until a poke goes all the way down: that is
   the cell the block left.
3. When only one candidate is left it is inferred without a poke (`--poke-all` pokes everything).

## How the poke works

1. Close the gripper, move the fingertips 12 cm above the cell center (RRT in joint space).
2. Push straight down slowly toward a point 0.5 cm above the table with a Cartesian impedance move
   (`goto_pose`): stiff sideways and in rotation so the finger stays vertical, compliant in z (600 N/m).
3. With a block the fingertip stalls on its top face and the controller keeps pushing (about 20 N at
   most); without one it goes all the way down. The move always runs to the end, then holds 0.7 s.
4. During the hold, read the fingertip height and the external force the robot estimates from its
   joint torques. The cell holds a **block** if the height is more than 17.5 mm above an empty poke
   **or** the force differs from an empty poke by more than 6 N (`BLOCK_MARGIN`, `FORCE_MARGIN`).
5. Go back up.

## The feedback signal (for the report)

A blocked poke shows up in the joint torques: the Franka estimates the external force at the fingertip
from its joint torque sensors (`fa.get_ee_force_torque()`). With no block the force at the end of the
poke stays near its empty-poke value; with a block it rises while the fingertip is stalled on the block
and the controller pushes. The robot uses that end-of-poke force (and the fingertip height) to decide.
The force is not used to stop the move early: while the arm moves the estimate drifts by several N
(`--force-stop` turns the early stop on; the simulation always uses it).

Every poke (sim and robot) saves its signals to `poke_logs/*.npz`: time, the 7 joint torques, the
estimated force and the fingertip height. Plot them with

```bash
python3 plot_pokes.py                       # all logs -> poke_signal.png
python3 plot_pokes.py --source real -o poke_signal_real.png
```

`poke_signal_sim.png` is an example from simulation. For a clean figure from the robot, clear
`poke_logs/`, run `python3 run_real.py --test-poke 5` once with a block and once without, then plot.

## Run in simulation (laptop: `mujoco`, `numpy`)

```bash
python sim_game.py                         # viewer, random simulated human
python sim_game.py --human ask             # you type the human's moves; asks who moves first
python sim_game.py --headless --games 5 --human perfect --human-first
python sim_game.py --check-all             # every poke, stack->cell and cell->cell plan
MUJOCO_GL=egl python sim_game.py --headless --video game.mp4
```

## Run on the robot (course docker on the user PC, frankapy running)

```bash
python3 run_real.py --dry-run        # no robot; prints commands, you answer the pokes
python3 run_real.py --mark           # fingertip hovers 1 cm over each cell and the stack spot: tape the board
python3 run_real.py --calibrate      # ONCE, on an empty board: saves calibration.json
python3 run_real.py --test-poke 5    # poke cell 5 three times, with and without a block; check readings
python3 run_real.py --step           # full game, Enter before every step
python3 run_real.py                  # full game; asks who moves first (or pass --robot-first / --human-first)
python3 run_real.py --poke-all       # poke every candidate cell each turn
```

**Calibration (once):** `python3 run_real.py --calibrate` pokes all 9 cells of an empty board and saves
the height and force at the end of each empty poke to `calibration.json`. Games load that file and
compare every poke with it. Redo it only if the board or robot moves, or the layout in `board.py`
changes. Every poke prints its heights and the two comparisons.

Things to tune on hardware (top of `run_real.py` and `board.py`):

- `scene.TABLE_Z` (Lab 2 value 0.015). `--test-poke` on an empty cell should end near 20 mm, on a block near 55 mm.
  If the table is really higher or lower, change `TABLE_Z`; the decision height is `POKE_THRESHOLD` (37.5 mm).
- `POKE_IMPEDANCE`, `POKE_TIME`.

## Safety

Same rules as Lab 2: `--dry-run`, then `--step`, hand on the e-stop. Keep hands off the board while the
robot moves; press Enter only after your hand is clear. The frankapy calls used for the poke
(`goto_pose(..., block=False)`, `get_ee_force_torque`, `stop_skill`, `is_skill_done`) are untested on
hardware, so run `--test-poke` first.
