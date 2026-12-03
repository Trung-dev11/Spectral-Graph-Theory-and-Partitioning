"""
=====================================================================
 GROUP 2 - PART C: GERRYMANDERING CASE STUDY (Section 1.5)
=====================================================================
 C1. Build the adjacency matrix A and the Laplacian L of the 16 census
     blocks (2000-2015), compute the Fiedler vector and split the blocks
     by its sign: first into 2 parts, then the larger part again.
 C2. Give every block a (hypothetical) population, compute the
     population of each district, and improve the balance by moving
     boundary blocks. Report populations BEFORE and AFTER.
 C3. Repeat the partition with the NORMALIZED Laplacian and compare.

 Only ideas from the book are used:
   L = D - A, eigenvalues/eigenvectors of L, the Fiedler vector, the
   sign split, the normalized Laplacian T L T with T = D^(-1/2), and
   "a graph is connected  <=>  lambda_2 > 0"  (our part A3).

 Libraries: numpy (required), matplotlib (only for the figures).
     python -m pip install numpy matplotlib
 Run:
     python PartC_case_study.py
 Figures are saved in the folder  figures/
=====================================================================
"""

import os
import sys

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Print floats with 3 decimals (report rounding rule)
np.set_printoptions(precision=3, suppress=True, linewidth=120)

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


# =====================================================================
# PART 0. DATA
# =====================================================================
# Each census block is one VERTEX. Row/column k of A <-> block 2000 + k.
BLOCKS = list(range(2000, 2016))

# Binary adjacency matrix from the book (p. 33): A[i, j] = 1 if block i
# and block j share a boundary.
A_BOOK = np.array([
    # 00 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15
    [0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],   # 2000
    [1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],   # 2001
    [1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],   # 2002
    [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],   # 2003
    [1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0],   # 2004
    [0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0],   # 2005
    [0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],   # 2006
    [0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0],   # 2007
    [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],   # 2008
    [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],   # 2009
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0],   # 2010
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1],   # 2011
    [0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0],   # 2012
    [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1],   # 2013
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],   # 2014
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0],   # 2015
])

# Edge list read off A (upper triangle only, so every edge appears once)
EDGES = [(BLOCKS[i], BLOCKS[j])
         for i in range(len(BLOCKS)) for j in range(i + 1, len(BLOCKS))
         if A_BOOK[i, j] == 1]

# HYPOTHETICAL populations for C2 (the book gives no population data)
POPULATION = {
    2000: 310, 2001: 180, 2002: 150, 2003: 220, 2004: 140,
    2005: 120, 2006: 110, 2007: 130, 2008: 160, 2009: 125,
    2010: 170, 2011: 190, 2012: 135, 2013: 260, 2014: 150,
    2015: 175,
}

# C2: boundary blocks we move BY HAND, in this order:
#   (block, from district, to district)   districts numbered 1, 2, 3
# District 1 is far too large, so we give away blocks that lie on its
# border with the two smaller districts.
MOVES = [
    (2013, 1, 2),
    (2004, 1, 3),
    (2012, 1, 3),
]

# Approximate positions of the blocks on the map of Figure 1.23 (drawing only)
POSITION = {
    2000: (4.2, 6.6), 2001: (4.3, 5.9), 2002: (4.6, 6.3), 2003: (5.1, 6.6),
    2004: (4.0, 5.3), 2005: (3.6, 4.4), 2006: (3.4, 5.0), 2007: (2.9, 4.4),
    2008: (2.3, 3.8), 2009: (3.2, 3.9), 2010: (3.7, 3.7), 2011: (4.5, 4.4),
    2012: (4.4, 5.3), 2013: (5.2, 4.8), 2014: (4.5, 3.0), 2015: (4.9, 3.7),
}


# =====================================================================
# PART 1. HELPER FUNCTIONS
# =====================================================================
def adjacency_matrix(nodes):
    """A[i, j] = 1 if nodes[i] and nodes[j] share a boundary.

    Only edges with BOTH ends in 'nodes' are kept, so the same function
    also gives the adjacency matrix of a subgraph (for example G1).
    """
    pos = {v: i for i, v in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for u, v in EDGES:
        if u in pos and v in pos:
            A[pos[u], pos[v]] = 1
            A[pos[v], pos[u]] = 1          # undirected graph -> symmetric A
    return A


def laplacian(A):
    """L = D - A, where D is the diagonal matrix of vertex degrees."""
    return np.diag(A.sum(axis=1)) - A


def normalized_laplacian(A):
    """Normalized Laplacian T L T with T = D^(-1/2)."""
    T = np.diag(1.0 / np.sqrt(A.sum(axis=1)))
    return T @ laplacian(A) @ T


def fiedler_split(nodes, normalized=False):
    """A -> L (or normalized L) -> Fiedler vector -> split by sign.

    np.linalg.eigh is for SYMMETRIC matrices: real eigenvalues sorted in
    increasing order, orthonormal eigenvectors stored as COLUMNS, so
    column 1 is the Fiedler vector v2.
    v and -v are both eigenvectors; we make the last entry positive so
    every run prints the same signs. The partition does not change.
    """
    A = adjacency_matrix(nodes)
    M = normalized_laplacian(A) if normalized else laplacian(A)
    eigenvalues, eigenvectors = np.linalg.eigh(M)
    v2 = eigenvectors[:, 1]
    if v2[-1] < 0:
        v2 = -v2
    negative = [b for b, x in zip(nodes, v2) if x < 0]
    non_negative = [b for b, x in zip(nodes, v2) if x >= 0]
    return eigenvalues, v2, negative, non_negative


def is_connected(nodes):
    """Contiguity check with part A3: a graph is connected exactly when
    the second smallest eigenvalue of its Laplacian is > 0."""
    if len(nodes) == 1:
        return True
    lambda_2 = np.linalg.eigvalsh(laplacian(adjacency_matrix(nodes)))[1]
    return lambda_2 > 1e-9


def warn_near_zero(nodes, v):
    """Print the blocks whose Fiedler entry is almost 0. Such a block lies
    on the border between the two parts: a tiny change in the data could
    move it to the other side."""
    for b, x in zip(nodes, v):
        if abs(x) < 0.01:
            print(f"  WARNING: block {b} has entry {x:+.3f} -> fragile, it sits on the border")


def cut_edges(part_a, part_b):
    """Edges with one end in part_a and the other end in part_b."""
    return [(u, v) for u, v in EDGES
            if (u in part_a and v in part_b) or (u in part_b and v in part_a)]


def population_table(districts, title):
    """Print population of each district and deviation from the ideal."""
    total = sum(POPULATION.values())
    ideal = total / len(districts)
    print(f"\n{title}")
    print(f"  Total population = {total}, ideal per district = {ideal:.1f}")
    print(f"  {'District':<10}{'Population':>11}{'Deviation (%)':>15}   Blocks")
    pops = []
    for i, d in enumerate(districts, 1):
        pop = sum(POPULATION[b] for b in d)
        pops.append(pop)
        print(f"  {i:<10}{pop:>11}{100 * (pop - ideal) / ideal:>+15.1f}   {sorted(d)}")
    print(f"  Largest - smallest = {max(pops) - min(pops)}")


# =====================================================================
# PART 2. MAIN PROGRAM
# =====================================================================
if __name__ == "__main__":

    # ---------------------------------------------------------------
    # C1 - STEP 1: split the 16 blocks into 2 parts (Figure 1.22)
    # ---------------------------------------------------------------
    print("=" * 66)
    print("C1 - STEP 1: SPLIT 16 BLOCKS INTO 2 PARTS")
    print("=" * 66)
    print("Number of edges (shared boundaries):", len(EDGES))
    print("Degrees (diagonal of L):", np.diag(laplacian(A_BOOK)).astype(int))

    eigenvalues, v2, part_neg, part_pos = fiedler_split(BLOCKS)
    print("\nEigenvalues of L:", eigenvalues)
    print(f"lambda_1 = {abs(eigenvalues[0]):.3f},"
          f" lambda_2 = {eigenvalues[1]:.3f} (> 0, so the graph is connected)")
    print("Block   Fiedler entry")
    for b, x in zip(BLOCKS, v2):
        print(f"{b:<7}{x:>+10.3f}")
    warn_near_zero(BLOCKS, v2)

    # Name the parts by SIZE: G1 = larger part, G2 = smaller part
    G1, G2 = (part_pos, part_neg) if len(part_pos) >= len(part_neg) else (part_neg, part_pos)
    print("G1 =", G1)
    print("G2 =", G2)
    print("Cut edges:", cut_edges(G1, G2))
    print("G1 contiguous:", is_connected(G1), "| G2 contiguous:", is_connected(G2))

    # ---------------------------------------------------------------
    # C1 - STEP 2: split G1 again (Figure 1.23)
    # ---------------------------------------------------------------
    print("\n" + "=" * 66)
    print("C1 - STEP 2: SPLIT G1 AGAIN")
    print("=" * 66)
    ev1, v_g1, part1, part2 = fiedler_split(G1)
    print("Eigenvalues of L1 (decreasing):", np.round(ev1[::-1], 1))
    print("Fiedler vector of G1 =", v_g1)
    warn_near_zero(G1, v_g1)
    print("District 1:", part1)
    print("District 2:", part2)
    print("Cut edges:", cut_edges(part1, part2))

    three_districts = [part1, part2, G2]
    for i, d in enumerate(three_districts, 1):
        print(f"District {i} contiguous: {is_connected(d)}")

    # ---------------------------------------------------------------
    # C2: POPULATION BALANCE
    # ---------------------------------------------------------------
    print("\n" + "=" * 66)
    print("C2 - POPULATION BALANCE (HYPOTHETICAL populations)")
    print("=" * 66)
    population_table(three_districts, "BEFORE balancing:")

    print("\nMoving boundary blocks (chosen by hand, see MOVES):")
    balanced = [set(d) for d in three_districts]
    A_all = adjacency_matrix(BLOCKS)
    for step, (block, source, target) in enumerate(MOVES, 1):
        # A block may only move to a district it shares a boundary with
        touches = any(A_all[BLOCKS.index(block), BLOCKS.index(t)] == 1
                      for t in balanced[target - 1])
        balanced[source - 1].remove(block)
        balanced[target - 1].add(block)
        print(f"  Move {step}: block {block} from district {source} to district {target}"
              f" | adjacent to district {target}: {touches}"
              f" | district {source} still contiguous: {is_connected(sorted(balanced[source - 1]))}")
    balanced = [sorted(d) for d in balanced]

    population_table(balanced, "AFTER balancing:")
    for i, d in enumerate(balanced, 1):
        print(f"  District {i} contiguous: {is_connected(d)}")

    # ---------------------------------------------------------------
    # C3: NORMALIZED LAPLACIAN
    # ---------------------------------------------------------------
    print("\n" + "=" * 66)
    print("C3 - COMPARISON WITH THE NORMALIZED LAPLACIAN")
    print("=" * 66)
    ev_n, vn, n_neg, n_pos = fiedler_split(BLOCKS, normalized=True)
    print("Eigenvalues of the normalized Laplacian (always in [0, 2]):", ev_n)
    print(f"lambda_2 (normalized) = {ev_n[1]:.3f}")
    print("Block   Fiedler entry (normalized)")
    for b, x in zip(BLOCKS, vn):
        print(f"{b:<7}{x:>+10.3f}")
    warn_near_zero(BLOCKS, vn)
    G1n, G2n = (n_pos, n_neg) if len(n_pos) >= len(n_neg) else (n_neg, n_pos)
    print("Step 1 - normalized:  ", G1n, "|", G2n)
    print("Step 1 - unnormalized:", G1, "|", G2)

    _, vn1, m1, m2 = fiedler_split(G1n, normalized=True)
    warn_near_zero(G1n, vn1)
    print("\nStep 2 - normalized:  ", m1, "|", m2)
    print("Step 2 - unnormalized:", part1, "|", part2)
    normalized_districts = [m1, m2, G2n]
    for i, d in enumerate(normalized_districts, 1):
        print(f"District {i} contiguous: {is_connected(d)}")
    population_table(normalized_districts, "Populations of the normalized partition:")


# =====================================================================
# PART 3. FIGURES (drawing only, no new computation)
# =====================================================================
def draw_districts(districts, filename, title):
    """Draw the graph on the plane, one grey level per district."""
    try:
        import matplotlib
        matplotlib.use("Agg")                 # save to file, no window
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"  (matplotlib not installed -> figure {filename} skipped)")
        return
    os.makedirs(FIG_DIR, exist_ok=True)
    colors = ["#9e9e9e", "#d9d9d9", "#5f5f5f", "#bcbcbc"]
    fig, ax = plt.subplots(figsize=(6, 5))
    for u, v in EDGES:
        (x1, y1), (x2, y2) = POSITION[u], POSITION[v]
        ax.plot([x1, x2], [y1, y2], color="black", linewidth=0.8, zorder=1)
    for k, d in enumerate(districts):
        c = colors[k % len(colors)]
        for b in d:
            x, y = POSITION[b]
            ax.scatter(x, y, s=650, color=c, edgecolors="black", zorder=2)
            ax.text(x, y, str(b), ha="center", va="center", fontsize=7, zorder=3,
                    color="white" if c == "#5f5f5f" else "black")
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    path = os.path.join(FIG_DIR, filename)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  Figure saved: {path}")


if __name__ == "__main__":
    print("\n" + "=" * 66)
    print("FIGURES")
    print("=" * 66)
    draw_districts(three_districts, "C1_three_districts.png",
                   "C1: three districts from Fiedler vectors")
    draw_districts(balanced, "C2_balanced_districts.png",
                   "C2: districts after population balancing")
    draw_districts(normalized_districts, "C3_normalized_districts.png",
                   "C3: districts from the normalized Laplacian")
