"""GPT move selection. The caller supplies the API request and experiment log."""
import random
from time import monotonic

from .game import Game, Move, format_move, parse_move


def choose_move(game: Game, request, record) -> Move:
    legal = game.legal_moves()
    if game.turn != "robot" or not legal:
        raise ValueError("A robot turn with legal moves is required.")
    prompt = (
        "Play Nine Holes as R against H. Points 1–9 run row by row. "
        "Take turns placing three pieces each on empty points. "
        "Then move any one of your pieces to any empty point. "
        "Three in a row, column or main diagonal wins. "
        "Twelve total slides without a winner is a draw. Try to win.\n"
        f"Robot turn. Phase: {game.phase}. Slides played: {game.slides}.\n"
        f"{game.diagram()}\nLegal moves: {', '.join(map(format_move, legal))}. "
        "Reply with exactly one listed move, numbers only."
    )
    return _ask(prompt, request, record, lambda answer: parse_move(answer, game),
                lambda: random.choice(legal), "move")


def plan_search(game, request, record):
    """Rank possible changed points using only the board BEFORE the hidden human move."""
    moves = game.legal_moves()
    if game.turn != "human" or not moves:
        raise ValueError("Search planning requires a live human turn.")
    points = sorted({point for move in moves for point in move})
    prompt = (
        "Plan a tactile search in Nine Holes. Points 1–9 run row by row. "
        "This is the remembered board BEFORE one legal human move. H = human, R = robot. "
        "Players place three pieces each, then move one own piece to any empty point. "
        "Three in a row, column or diagonal wins. Prioritize likely winning or blocking moves. "
        "Rank the candidate points to probe. The robot searches previously empty points "
        "for the new block first. During movement it then searches old H points for the source. "
        "Within each group it follows your order and stops when the change is identified. "
        f"Phase: {game.phase}.\n{game.diagram()}\nCandidates: {points}. "
        "Reply with every candidate number exactly once, separated by spaces."
    )

    def parse_order(answer):
        words = answer.split()
        if sorted(words) != sorted(map(str, points)):
            raise ValueError("Include every listed point exactly once, separated by spaces.")
        return tuple(map(int, words))

    return _ask(prompt, request, record, parse_order, lambda: tuple(points), "search")


def _ask(prompt, request, record, parse, fallback, purpose):
    messages = [{"role": "user", "content": prompt}]
    for attempt in range(1, 5):
        started = monotonic()
        try:
            answer = request(messages)
        except RuntimeError as exc:
            record(event="api_error", attempt=attempt, purpose=purpose, messages=messages,
                   seconds=monotonic() - started, error=str(exc))
            raise
        elapsed = monotonic() - started
        try:
            result = parse(answer)
        except ValueError as exc:
            record(event="invalid", attempt=attempt, purpose=purpose, messages=messages,
                   answer=answer, seconds=elapsed, reason=str(exc))
            messages = [*messages, {"role": "assistant", "content": answer},
                        {"role": "user", "content": f"{exc} Follow the requested reply format."}]
        else:
            record(event="accepted", attempt=attempt, purpose=purpose, messages=messages,
                   answer=answer, seconds=elapsed)
            return result
    result = fallback()
    if purpose == "move":
        record(event="random_fallback", move=result)
    else:
        record(event="search_fallback", order=result)
    return result


def openai_request(model):
    from openai import APIError, OpenAI

    client = OpenAI(timeout=20.0, max_retries=0)

    def request(messages):
        try:
            reply = client.chat.completions.create(model=model, messages=messages)
        except APIError as exc:
            # Provider error bodies can contain credential fragments.
            raise RuntimeError(f"OpenAI request failed ({type(exc).__name__}).") from exc
        if not reply.choices:
            return ""
        return reply.choices[0].message.content or ""

    return request
