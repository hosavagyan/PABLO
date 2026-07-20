"""
Standalone proof that the O(1) condensed-index arithmetic used in
IMIPD.similarity_measuring_patterns reproduces the original O(N^2)
pair_cases.index(...) result exactly, for every ordered pair (a, b), a < b.

Reproduces the exact construction from Auto_IMPID.creat_pairwise_distance:
    pair_cases = [(a,b) for idx,a in enumerate(index) for b in index[idx+1:]]
    start_search_points[k] = k*N - (i+k); i += k   (running i)

New arithmetic under test (from IMIPD.py):
    a < b:  paired_index = start_search_points[a] + (b - a - 1)
"""

def build(N):
    index = list(range(N))
    pair_cases = [(a, b) for idx, a in enumerate(index) for b in index[idx + 1:]]
    i = 0
    start_search_points = []
    for k in range(N):
        start_search_points.append(k * N - (i + k))
        i += k
    return pair_cases, start_search_points


def check(N):
    pair_cases, ssp = build(N)
    for a in range(N):
        for b in range(N):
            if a == b:
                continue
            lo, hi = (a, b) if a < b else (b, a)
            # original behavior: linear search starting at the hint
            expected = pair_cases.index((lo, hi), ssp[lo])
            # new arithmetic
            got = ssp[lo] + (hi - lo - 1)
            assert got == expected, f"N={N} pair=({lo},{hi}) got={got} expected={expected}"
            # also confirm it actually points at the right tuple
            assert pair_cases[got] == (lo, hi), f"N={N} idx={got} -> {pair_cases[got]} != {(lo, hi)}"
    return len(pair_cases)


if __name__ == "__main__":
    for N in [2, 3, 5, 8, 16, 33, 64, 100, 257]:
        n_pairs = check(N)
        print(f"N={N:4d}: OK  ({n_pairs} pairs verified)")
    print("\nALL PASS — condensed-index arithmetic is identical to pair_cases.index() for every pair.")
