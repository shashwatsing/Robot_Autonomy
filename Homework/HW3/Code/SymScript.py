import SymPlanner as sp

# DO NOT MODIFY - start
# -------------------------------------------------------------------------------
def make_Room_domain():
    # Move from a room to the hallway
    go_to_hall = sp.ActionSchema(
        name="go-to-hall",
        parameters=("?r",),
        preconds=(("in", ("robot", "?r")),),
        add_effects=(("in", ("robot", "hall")),),
        del_effects=(("in", ("robot", "?r")),),
    )

    # Move from the hallway to a room
    go_to_room = sp.ActionSchema(
        name="go-to-room",
        parameters=("?r",),
        preconds=(
            ("in", ("robot", "hall")),
            ("room", ("?r",)),
        ),
        add_effects=(("in", ("robot", "?r")),),
        del_effects=(("in", ("robot", "hall")),),
    )

    # Pick up an object in the current room (unlimited carry)
    pick = sp.ActionSchema(
        name="pick",
        parameters=("?o", "?l"),
        preconds=(
            ("in", ("robot", "?l")),
            ("in", ("?o", "?l")),
        ),
        add_effects=(("carrying", ("?o",)),),
        del_effects=(("in", ("?o", "?l")),),
    )

    # Place an object the robot is carrying into the current room
    place = sp.ActionSchema(
        name="place",
        parameters=("?o", "?l"),
        preconds=(
            ("in", ("robot", "?l")),
            ("carrying", ("?o",)),
            ("room", ("?l",)),  # disallow placing in the hall
        ),
        add_effects=(("in", ("?o", "?l")),),
        del_effects=(("carrying", ("?o",)),),
    )

    return [go_to_hall, go_to_room, pick, place]

# DO NOT MODIFY - end
# -------------------------------------------------------------------------------

def make_Block_domain():
    # TODO 1.1: Define action schemas for different actions that you think would be required to solve problems in the Block World Domain.
    # Hint: Check the problem in make_Block_problem() to get an idea of the actions required to solve it.
    # The Block problem's init has no gripper facts (e.g. handempty), so each action
    # picks up and places a block in one step. "on(?y, ?w)" acts as an "is a block"
    # test: every block sits on something, the table never does.

    # Move block ?x from block ?y onto block ?z
    move = sp.ActionSchema(
        name="move",
        parameters=("?x", "?y", "?z"),
        preconds=(
            ("on", ("?x", "?y")),
            ("clear", ("?x",)),
            ("on", ("?y", "?w")),  # ?y is a block, not the table
            ("clear", ("?z",)),
            ("on", ("?z", "?v")),  # ?z is a block, not the table
        ),
        add_effects=(("on", ("?x", "?z")), ("clear", ("?y",))),
        del_effects=(("on", ("?x", "?y")), ("clear", ("?z",))),
    )

    # Move block ?x from block ?y onto the table
    move_to_table = sp.ActionSchema(
        name="move-to-table",
        parameters=("?x", "?y"),
        preconds=(
            ("on", ("?x", "?y")),
            ("clear", ("?x",)),
            ("on", ("?y", "?w")),  # ?y is a block
        ),
        add_effects=(("on", ("?x", "table")), ("clear", ("?y",))),
        del_effects=(("on", ("?x", "?y")),),
    )

    # Move block ?x from the table onto block ?z
    move_from_table = sp.ActionSchema(
        name="move-from-table",
        parameters=("?x", "?z"),
        preconds=(
            ("on", ("?x", "table")),
            ("clear", ("?x",)),
            ("clear", ("?z",)),
            ("on", ("?z", "?v")),  # ?z is a block
        ),
        add_effects=(("on", ("?x", "?z")),),
        del_effects=(("on", ("?x", "table")), ("clear", ("?z",))),
    )

    return [move, move_to_table, move_from_table]


def make_Room_problem():

    init = {
        # Static facts
        ("room", ("kitchen",)),
        ("room", ("garden",)),
        ("room", ("office",)),
        ("room", ("living",)),
        # Robot start
        ("in", ("robot", "kitchen")),
        # Objects start
        ("in", ("knife", "office")),
        ("in", ("paper", "office")),
        ("in", ("lemon", "living")),
        ("in", ("strawberry", "garden")),
    }

    goal = {
        ("in", ("lemon", "garden")),
        ("in", ("knife", "kitchen")),
        ("in", ("strawberry", "kitchen")),
        ("in", ("robot", "kitchen")),
        # (paper can be anywhere)
    }
    return init, goal


def make_Block_problem():
    init = {
        ("on", ("a", "b")),
        ("on", ("b", "table")),
        ("on", ("c", "table")),
        ("clear", ("a",)),
        ("clear", ("c",)),
    }
    goal = {
        ("on", ("a", "b")),
        ("on", ("b", "c")),
    }
    return init, goal


def make_Block2_problem():
    # TODO 1.4: Write out the initial and goal states for the problem illustrated in the handout.
    init = {
        # Stack 1 (bottom to top): C, B, A
        ("on", ("c", "table")),
        ("on", ("b", "c")),
        ("on", ("a", "b")),
        # Stack 2 (bottom to top): F, D, E
        ("on", ("f", "table")),
        ("on", ("d", "f")),
        ("on", ("e", "d")),
        ("clear", ("a",)),
        ("clear", ("e",)),
    }
    goal = {
        # Stack 1 (bottom to top): A, D, C
        ("on", ("a", "table")),
        ("on", ("d", "a")),
        ("on", ("c", "d")),
        # Stack 2 (bottom to top): F, B, E
        ("on", ("f", "table")),
        ("on", ("b", "f")),
        ("on", ("e", "b")),
    }
    return init, goal


if __name__ == "__main__":

    # This block solves the Room problem. Run it after you have implemented discrete search and then feel free to comment it out.
    planner = sp.Planner(make_Room_domain())
    init, goal = make_Room_problem()
    plan = planner.plan(init, goal)  # <-- TODO 1.2: Implement in SymPlanner.py
    if plan is None:
        print("No plan found.")
    else:
        print("Plan:")
        for step, act in enumerate(plan, 1):
            print(f"{step:02d}. {act.label()}")

    # TODO 1.3: Solve the Block problem using make_Block_domain() and sp.Planner().
    planner = sp.Planner(make_Block_domain())
    init, goal = make_Block_problem()
    plan = planner.plan(init, goal)
    print("\nBlock problem:")
    if plan is None:
        print("No plan found.")
    else:
        print("Plan:")
        for step, act in enumerate(plan, 1):
            print(f"{step:02d}. {act.label()}")

    # TODO 1.4: Solve the Block2 problem.
    init, goal = make_Block2_problem()
    plan = planner.plan(init, goal)
    print("\nBlock2 problem:")
    if plan is None:
        print("No plan found.")
    else:
        print("Plan:")
        for step, act in enumerate(plan, 1):
            print(f"{step:02d}. {act.label()}")
