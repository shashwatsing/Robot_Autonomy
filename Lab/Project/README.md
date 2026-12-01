# Touch-Sensing Nine Holes

Run the terminal game from this directory with Python 3.9 or newer.

```sh
python3 -m morris --local
```

Enter one point number to place a block, or two numbers such as `1 8` to move your piece from 1 to 8. After placement, any empty point is a legal destination. Empty points display their numbers. In local mode one person can type moves for both players. The human starts by default. Use `--first robot` for a robot opening.

In this project, rows, columns and both diagonals win. Either player can open on any of the nine points. After six movement turns each without a win, the game ends in a draw.

For GPT play, install the client in your Python environment with `python3 -m pip install openai` and configure `OPENAI_API_KEY` and `OPENAI_MODEL` in your shell. Run `python3 -m morris`. Use `--model MODEL_ID` to override the model for one run.

Each GPT game appends events to `morris_games.jsonl` (override with `--log PATH`). Events carry a game ID and include the model, prompts, replies, request times, moves and outcome. An illegal or unreadable reply gets up to three retries, followed by a random legal move. A connection or API error ends the run and is logged separately.

Run the rules and GPT controller tests with `python3 -m unittest discover -s tests -v`.

## Play a full game in MuJoCo

To play blue against the red Franka with offline minimax, run this from the project directory:

```sh
conda activate mujoco
mjpython -m morris.sim_game --minimax --view
```

Enter one empty point at `Human point>`. Once both players have placed three blocks, enter your source and destination at `Human from to>`, for example `1 8` if your block is on 1 and 8 is empty. The Franka probes to identify your move, then uses the sensed board to choose and execute its reply. This mode runs without an API key.

From this directory, watch a complete offline game with the same six pieces from start to finish:

```sh
conda activate mujoco
mjpython -m morris.sim_game --demo --view
```

Red is the Franka and blue is the human. The demo scripts the decisions for both players. The robot picks its first three pieces from the red supply, then moves its own pieces on the board. After the human moves, the Franka searches previously empty points until it touches the new block. In the movement phase it also identifies the vacated point among the human’s previous pieces. The program commits that move to board memory, checks the outcome, and passes the updated board to the robot’s move planner if the game continues. The viewer stays on the final board until closed.

To type both players’ moves, replace `--demo` with `--local`. Enter one point during placement or two points during movement. To play against GPT, omit both flags and configure `OPENAI_API_KEY` and `OPENAI_MODEL` in the MuJoCo environment with the `openai` package installed. The human's terminal input moves a blue block in the simulation. GPT first ranks probe candidates using the board as remembered before the human turn. The touch detector establishes occupancy. After the board update, GPT chooses a legal robot move; the robot executes it using its motion library. Demo and local modes use point-number order for the search. MuJoCo checks the sensed board against the physical pieces after each move.

The human starts by default. Add `--first robot` to change that or `--verify` to additionally audit all nine points on human turns (off by default). For headless execution use `python -m morris.sim_game --demo`. Search plans, poke results, played moves, GPT attempts (in GPT mode), turn times and outcomes are recorded in `morris_sim_games.jsonl`. Choose another file with `--log PATH`.

## MuJoCo motion library

From this directory, activate the existing Lab 3 environment and replay the robot's winning move from point 1 to point 8. On macOS the interactive viewer uses `mjpython`. Close the viewer to exit.

```sh
conda activate mujoco
mjpython -m morris.replay --view
```

Run `python -m morris.replay` for headless playback. This loads `morris/motions.json`, moves the red piece in MuJoCo, and verifies the positions of all six pieces. The example starts with the pieces already placed.

Run `python -m morris.motion` to rebuild the library and validate it before export. Each motion stores joint-angle targets (radians), gripper actuator targets (metres per finger), and segment durations (seconds) for the Lab 3 simulator. Picks and placements begin and end at home. To visit a point for sensing, run its hover motion and then the matching return motion. The touch demo below runs the guarded sensing stroke between these motions.

The simulated board uses **8.5 cm spacing** and is centred at **(0.43, 0) m** in the robot frame. The three supply slots are at **y = 0.20 m**. With the Lab 3 fully open gripper, a 5.5 cm board disturbed point 2 during a pick from point 1. At 8.5 cm all 12 transfer trials passed: nine board picks, three supply picks, and placements covering all nine points. Board hovers were checked above occupied points. The trials used centred, upright cubes at every other board and supply position. Repeated transfers revealed a forward release bias. With a 3.5 mm correction along the robot base x-axis at release, the worst placement error in the 12 transfer trials was 1.1 mm in the table plane and the closest sampled arm-to-shelf distance was 34.9 mm. Real-robot calibration and off-centre block trials are still pending.

## Sense a human turn in MuJoCo

From this directory, with the `mujoco` environment active, watch the Franka find the human's winning move from 1 to 8:

```sh
mjpython -m morris.touch --view
```

The movement demo starts with human pieces at 1, 7 and 9, and robot pieces at 2, 4 and 5. The placement demo starts with one human piece at 1 and one robot piece at 2. The simulator applies one human move before probing. Use `--move` to set that move. For example:

```sh
mjpython -m morris.touch --phase placement --move 5 --view
python -m morris.touch --move "9 6" --offset-mm -10 0
```

To compare all seven joints, run the paired poke at board point 5. The simulated fingers close to a zero-width target. The probe checks that the measured aperture is within 0.1 mm of zero before descending at the block center.

```sh
mjpython -m morris.touch --check both --view
```

Use `python -m morris.touch --check both` for headless playback. Both commands save [the torque plot](poke_torques.png) in the current directory. It shows the external torque norm around contact and compares all seven joints at the same instant in both trials. External torque is shown in mN·m and motor torque in N·m. The empty trial continues to 20 mm above the table. The poke uses Cartesian impedance control: a virtual spring and damper guide the fingertips toward the moving position target. Torque feedback triggers retraction on contact. A force controller would instead regulate a specified contact force.

During descent, the probe reads the constraint torque at each of the seven simulated arm joints (`data.qfrc_constraint[:7]`). It combines them into one magnitude, the square root of the sum of the seven squared torques. When that magnitude exceeds 0.008 N·m the probe retracts and reports **BLOCK**. Reaching the target 20 mm above the table without crossing the threshold gives **NO BLOCK**. A failed descent is a motion error. Each reading prints the peak magnitude and threshold. On the Franka, the corresponding proprioceptive signal is `tau_ext_hat_filtered`, the estimated external torque at each arm joint after accounting for expected robot dynamics. The hardware threshold requires calibration. [Franka robot state reference](https://frankarobotics.github.io/libfranka/0.15.0/structfranka_1_1RobotState.html)

Fast inference assumes exactly one legal human move. In the movement phase it probes up to two previously empty points to find the destination and up to two previously human-occupied points to find the source. Use `--verify` to check all nine occupancies when a skipped move or extra block is possible. An ambiguous reading or inconsistent verification triggers one rescan. If the rescan also fails, the demo stops without updating the board. Occupancy alone cannot identify piece colours.

Use `python -m morris.touch_trials` for the headless physical probe checks. It tests each point empty, centered on a block, and with the block shifted 10 mm in each of four directions. It checks the blocks' positions and tilt after each probe.
