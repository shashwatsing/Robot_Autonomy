"""Run from Lab/Project with python3 -m morris."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from .game import Game, format_move, parse_move
from .gpt import choose_move, openai_request


def main():
    parser = argparse.ArgumentParser(description="Play touch-sensing Nine Holes in the terminal.")
    parser.add_argument("--local", action="store_true", help="type moves for both sides")
    parser.add_argument("--first", choices=("human", "robot"), default="human")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL"), help="OpenAI model ID")
    parser.add_argument("--log", type=Path, default=Path("morris_games.jsonl"))
    args = parser.parse_args()
    request = None
    if not args.local:
        if not args.model or not os.getenv("OPENAI_API_KEY"):
            parser.error("Set OPENAI_API_KEY and specify --model (or OPENAI_MODEL), or use --local.")
        try:
            request = openai_request(args.model)
        except ModuleNotFoundError:
            parser.error("Install the OpenAI client with python3 -m pip install openai.")
    game = Game(turn=args.first)
    game_id = uuid4().hex
    with (args.log.open("a", encoding="utf-8") if request else nullcontext()) as log:
        def record(**event):
            if log:
                entry = dict(game_id=game_id, time=datetime.now(timezone.utc).isoformat(),
                             model=args.model, **event)
                print(json.dumps(entry), file=log, flush=True)

        print("Nine Holes. H = human, R = robot. Empty points show their numbers.")
        print("After placement, move one of your pieces to any empty point.")
        record(event="start", game="nine_holes", first=game.turn)
        while not game.outcome:
            print(f"\n{game.diagram()}\n{game.turn.capitalize()} turn ({game.phase})")
            if request and game.turn == "robot":
                move = choose_move(game, request, record)
                print("Robot plays", format_move(move))
            else:
                hint = "point" if game.phase == "placement" else "from to"
                try:
                    move = parse_move(input(f"{hint}> "), game)
                except ValueError as exc:
                    print(exc)
                    continue
            record(event="move", player=game.turn, phase=game.phase, move=move)
            game = game.play(move)
        print(f"\n{game.diagram()}\nResult: {game.outcome}")
        record(event="end", outcome=game.outcome)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("Game stopped.")
    except (RuntimeError, OSError) as exc:
        sys.exit(str(exc))
