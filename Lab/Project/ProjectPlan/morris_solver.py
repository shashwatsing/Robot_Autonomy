"""Solve Three Men's Morris variants exactly (placement by minimax, movement by retrograde analysis)."""
from itertools import combinations
from functools import lru_cache
from collections import deque

ROWS = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8)]
DIAG = [(0,4,8),(2,4,6)]
def rc(i): return divmod(i,3)
ORTH = {i:[j for j in range(9) if abs(rc(i)[0]-rc(j)[0])+abs(rc(i)[1]-rc(j)[1])==1] for i in range(9)}
# diagonal board: diagonal lines run corner-centre-corner only
DIAGADJ = {i:set(ORTH[i]) for i in range(9)}
for a,b,c in DIAG:
    for p,q in [(a,b),(b,c)]: DIAGADJ[p].add(q); DIAGADJ[q].add(p)

VARIANTS = {
    "orthogonal board (rows/cols win, slide to orthogonal neighbour)": (ROWS, ORTH),
    "board with diagonals (8 lines win, slide along any drawn line)":  (ROWS+DIAG, DIAGADJ),
    "free moves (8 lines win, move to ANY empty cell)":               (ROWS+DIAG, {i:[j for j in range(9) if j!=i] for i in range(9)}),
}

def solve(lines, adj, blocked_loses=True):
    def line(s): return any(all(c in s for c in L) for L in lines)
    # movement-phase states: (mover, other) as frozensets of 3 cells; value from mover's view
    states = [(frozenset(a), frozenset(b)) for a in combinations(range(9),3)
              for b in combinations([c for c in range(9) if c not in a],3)]
    def moves(m, o):
        occ = m | o
        for f in m:
            for t in adj[f]:
                if t not in occ:
                    yield (o, (m - {f}) | {t})   # next state: other player to move
    val, cnt, preds = {}, {}, {s:[] for s in states}
    for s in states:
        ms = list(moves(*s)); cnt[s] = len(ms)
        for n in ms: preds[n].append(s)
    q = deque()
    for s in states:
        m, o = s
        if line(o): val[s] = -1; q.append(s)          # opponent just completed a line
        elif line(m): val[s] = +1; q.append(s)        # (only reachable at start of movement)
        elif cnt[s] == 0: val[s] = -1 if blocked_loses else 0; q.append(s)
    while q:
        s = q.popleft()
        for p in preds[s]:
            if p in val: continue
            if val[s] == -1: val[p] = +1; q.append(p)
            else:
                cnt[p] -= 1
                if cnt[p] == 0: val[p] = -1; q.append(p)
    mv = lambda s: val.get(s, 0)                       # unresolved = draw by repetition

    @lru_cache(None)
    def place(m, o):                                   # m = mover's cells, o = other's
        if line(o): return -1
        if len(m) == 3 and len(o) == 3: return mv((m, o))
        best = -2
        for c in range(9):
            if c in m or c in o: continue
            best = max(best, -place(o, m | {c}))
        return best
    e = frozenset()
    first = place(e, e)
    by_first = {c: -place(e, frozenset([c])) for c in range(9)}
    nonc = max(v for c, v in by_first.items() if c != 4)
    return first, by_first, nonc, sum(1 for s in states if s not in val)/len(states)

names = {1: "first player wins", 0: "draw", -1: "second player wins"}
for name, (lines, adj) in VARIANTS.items():
    first, byf, nonc, drawfrac = solve(lines, adj)
    print(f"{name}\n  perfect play: {names[first]};  if the first block may not go in the centre: {names[nonc]}")
    print("  value of each first placement (first player's view):", [byf[c] for c in range(9)])
    print(f"  movement-phase positions that are draws: {drawfrac:.0%}")
