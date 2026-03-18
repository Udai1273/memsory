"""
DEMO: How HNSW Builds and Searches — Step by Step
===================================================

This demo simulates HNSW with simple 2D vectors so you can SEE
what's happening. Real HNSW uses 1536 dimensions — same logic,
just impossible to visualize.

We'll use 2D points like (x, y) so you can picture them on a graph.
"""

import math


# ═══════════════════════════════════════════════════════
# HELPER: Distance between two 2D points
# ═══════════════════════════════════════════════════════

def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Euclidean distance between two 2D points."""
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)


# ═══════════════════════════════════════════════════════
# PART 1: BUILDING THE HNSW INDEX
# ═══════════════════════════════════════════════════════

def demo_build():
    print("=" * 70)
    print("PART 1: BUILDING THE HNSW INDEX (M=2, simplified)")
    print("=" * 70)
    print()
    print("  Imagine a 2D plane. Each memory is a point.")
    print("  M=2 means each node connects to at most 2 neighbors per layer.")
    print()
    
    # Our "memories" as 2D points
    # Picture these on a grid:
    #
    #   10 |              F(9,9)
    #    9 |
    #    8 |    C(3,8)
    #    7 |                    E(8,7)
    #    6 |
    #    5 |         D(5,5)
    #    4 |
    #    3 |  B(2,3)
    #    2 |                         
    #    1 | A(1,1)           
    #    0 +---------------------------
    #      0  1  2  3  4  5  6  7  8  9
    
    memories = {
        "A": (1, 1),   # "User likes tea"
        "B": (2, 3),   # "User is a developer"
        "C": (3, 8),   # "User lives in Berlin"
        "D": (5, 5),   # "User prefers Python"
        "E": (8, 7),   # "User works at a startup"
        "F": (9, 9),   # "User likes remote work"
    }
    
    print("  Our 6 memories as 2D points:")
    print()
    print("     10 |")
    print("      9 |              F")
    print("      8 |    C")
    print("      7 |                    E")
    print("      6 |")
    print("      5 |         D")
    print("      4 |")
    print("      3 |  B")
    print("      2 |")
    print("      1 | A")
    print("      0 +--+--+--+--+--+--+--+--+--+--")
    print("        0  1  2  3  4  5  6  7  8  9")
    print()
    
    # ── LAYER ASSIGNMENT ──
    # In real HNSW, each node is randomly assigned a max layer.
    # Higher layers are rarer (exponential distribution).
    # For this demo, we'll assign them manually.
    
    print("  ── Step 0: Assign layers (random in reality) ──")
    print()
    print("  Each node gets a random max layer. Higher = rarer.")
    print("  Think: most people are on local streets, few are on highways.")
    print()
    
    layers = {
        "A": 0,  # only on layer 0 (local street)
        "B": 0,  # only on layer 0
        "C": 1,  # on layers 0 and 1 (gets a highway connection)
        "D": 2,  # on layers 0, 1, and 2 (express lane!)
        "E": 0,  # only on layer 0
        "F": 1,  # on layers 0 and 1
    }
    
    for name, max_layer in sorted(layers.items(), key=lambda x: -x[1]):
        bars = "█" * (max_layer + 1)
        print(f"    {name} at {memories[name]}: max_layer={max_layer}  {bars}")
    
    # ── INSERT NODES ONE BY ONE ──
    
    # We'll build the graph step by step, M=2 (max 2 connections per layer)
    
    graph = {0: {}, 1: {}, 2: {}}  # layer → { node → [neighbors] }
    
    print()
    print("  ── Inserting nodes one by one (M=2) ──")
    print()
    
    # Insert A (first node, no neighbors to connect to)
    print("  Insert A(1,1) — first node, nothing to connect to")
    graph[0]["A"] = []
    print(f"    Layer 0: A[]")
    print()
    
    # Insert B
    print("  Insert B(2,3) — find nearest on layer 0, connect")
    dist_ba = distance(memories["B"], memories["A"])
    print(f"    Distance B→A: {dist_ba:.1f}")
    print(f"    Connect B↔A (only option)")
    graph[0]["B"] = ["A"]
    graph[0]["A"].append("B")
    print(f"    Layer 0: A[B]  B[A]")
    print()
    
    # Insert C (also goes on layer 1)
    print("  Insert C(3,8) — max_layer=1, so it appears on layers 0 AND 1")
    dist_ca = distance(memories["C"], memories["A"])
    dist_cb = distance(memories["C"], memories["B"])
    print(f"    Layer 0 distances: C→A={dist_ca:.1f}, C→B={dist_cb:.1f}")
    print(f"    B is closer ({dist_cb:.1f} < {dist_ca:.1f}) → connect C↔B")
    print(f"    Still have room (M=2) → also connect C↔A")
    graph[0]["C"] = ["B", "A"]
    graph[0]["B"].append("C")
    graph[0]["A"].append("C")
    graph[1]["C"] = []  # C is alone on layer 1 for now
    print(f"    Layer 0: A[B,C]  B[A,C]  C[B,A]")
    print(f"    Layer 1: C[]  (alone on the highway)")
    print()
    
    # Insert D (goes on layers 0, 1, AND 2)
    print("  Insert D(5,5) — max_layer=2 (express lane!)")
    dists = {name: distance(memories["D"], pos) for name, pos in memories.items() if name in graph[0]}
    for name, d in sorted(dists.items(), key=lambda x: x[1]):
        print(f"    Layer 0 distance D→{name}: {d:.1f}")
    print(f"    Nearest 2 (M=2): connect D↔B and D↔C")
    graph[0]["D"] = ["B", "C"]
    graph[0]["B"].append("D")
    graph[0]["C"].append("D")
    graph[1]["D"] = ["C"]  # on layer 1, connect to C (only other node there)
    graph[1]["C"].append("D")
    graph[2]["D"] = []  # alone on layer 2
    print(f"    Layer 0: A[B,C]  B[A,C,D]  C[B,A,D]  D[B,C]")
    print(f"    Layer 1: C[D]  D[C]  (highway connection)")
    print(f"    Layer 2: D[]  (express — entry point)")
    print()
    
    # Insert E
    print("  Insert E(8,7) — max_layer=0 (local streets only)")
    dists = {name: distance(memories["E"], pos) for name, pos in memories.items() if name in graph[0]}
    for name, d in sorted(dists.items(), key=lambda x: x[1])[:3]:
        print(f"    Distance E→{name}: {d:.1f}")
    print(f"    Nearest 2: connect E↔D and E↔C")
    graph[0]["E"] = ["D", "C"]
    graph[0]["D"].append("E")
    graph[0]["C"].append("E")
    print(f"    Layer 0: ...D[B,C,E]  C[B,A,D,E]  E[D,C]")
    print()
    
    # Insert F (goes on layers 0 and 1)
    print("  Insert F(9,9) — max_layer=1")
    dists = {name: distance(memories["F"], pos) for name, pos in memories.items() if name in graph[0]}
    for name, d in sorted(dists.items(), key=lambda x: x[1])[:3]:
        print(f"    Distance F→{name}: {d:.1f}")
    print(f"    Layer 0: connect F↔E and F↔D")
    graph[0]["F"] = ["E", "D"]
    graph[0]["E"].append("F")
    graph[0]["D"].append("F")
    graph[1]["F"] = ["D"]  # connect to D on layer 1
    graph[1]["D"].append("F")
    print(f"    Layer 1: C[D]  D[C,F]  F[D]")
    print()
    
    # ── FINAL GRAPH ──
    print("  ═══════════════════════════════════════════════")
    print("  FINAL HNSW GRAPH:")
    print("  ═══════════════════════════════════════════════")
    print()
    print("  Layer 2 (express):  D")
    print("                      │")
    print("  Layer 1 (highway):  C ──── D ──── F")
    print("                      │      │      │")
    print("  Layer 0 (streets):  A ── B ── C ── D ── E ── F")
    print("                       ╲   │ ╱  ╲ ╱  ╲ ╱")
    print("                        ╲  │╱    X    ╱")
    print("                         ╲ ╱╲   ╱ ╲  ╱")
    print("                          (cross-connections)")
    print()
    print("  Full neighbor lists:")
    for layer in [2, 1, 0]:
        nodes = graph[layer]
        if nodes:
            parts = [f"{n}→[{','.join(nbrs)}]" for n, nbrs in sorted(nodes.items())]
            print(f"    Layer {layer}: {', '.join(parts)}")
    print()
    
    return graph, memories


# ═══════════════════════════════════════════════════════
# PART 2: SEARCHING THE HNSW INDEX
# ═══════════════════════════════════════════════════════

def demo_search(graph, memories):
    print()
    print("=" * 70)
    print("PART 2: SEARCHING — Find 2 nearest neighbors to query Q(7,6)")
    print("=" * 70)
    print()
    
    query = (7, 6)
    K = 2  # find top 2
    
    print(f"  Query Q at {query}. Find {K} nearest memories.")
    print()
    
    # Show actual distances for reference
    print("  Actual distances (for reference — the algorithm doesn't know these upfront):")
    actual = sorted(
        [(name, distance(query, pos)) for name, pos in memories.items()],
        key=lambda x: x[1]
    )
    for name, d in actual:
        marker = " ← closest" if name == actual[0][0] else ""
        print(f"    Q→{name}{memories[name]}: {d:.1f}{marker}")
    print()
    
    # ── SEARCH STARTS ──
    
    print("  ── Search begins at top layer (Layer 2) ──")
    print()
    
    # Layer 2: only D is here
    step = 1
    current = "D"
    print(f"  Step {step}: Enter at Layer 2. Only node is D{memories['D']}")
    d_qd = distance(query, memories["D"])
    print(f"    Distance Q→D = {d_qd:.1f}")
    print(f"    No neighbors on layer 2 to check. D is the best we have.")
    print(f"    → Drop to Layer 1, carrying D as our best candidate.")
    print()
    
    # Layer 1: D's neighbors are C and F
    step += 1
    print(f"  Step {step}: Layer 1. Current best: D (dist={d_qd:.1f})")
    print(f"    D's layer-1 neighbors: C{memories['C']}, F{memories['F']}")
    d_qc = distance(query, memories["C"])
    d_qf = distance(query, memories["F"])
    print(f"    Distance Q→C = {d_qc:.1f}")
    print(f"    Distance Q→F = {d_qf:.1f}")
    
    # Pick the closest
    best_layer1 = min([("D", d_qd), ("C", d_qc), ("F", d_qf)], key=lambda x: x[1])
    print(f"    Best on layer 1: {best_layer1[0]} (dist={best_layer1[1]:.1f})")
    current = best_layer1[0]
    
    if current != "D":
        print(f"    → Moved to {current}! Check its neighbors too...")
        # check neighbors of new best
        for nbr in graph[1].get(current, []):
            d_nbr = distance(query, memories[nbr])
            print(f"    Distance Q→{nbr} = {d_nbr:.1f}")
    
    print(f"    → Can't improve further on layer 1. Drop to Layer 0.")
    print()
    
    # Layer 0: full search from current position
    step += 1
    current = best_layer1[0]
    print(f"  Step {step}: Layer 0. Starting from {current}")
    
    visited = set()
    candidates = [(current, distance(query, memories[current]))]
    visited.add(current)
    
    # Greedy BFS on layer 0
    iteration = 0
    while True:
        iteration += 1
        # Sort candidates, check the closest unexpanded one
        candidates.sort(key=lambda x: x[1])
        
        # Find next unexpanded candidate
        to_expand = None
        for name, d in candidates:
            if name not in visited or iteration <= 3:  # allow revisit for demo
                to_expand = (name, d)
                break
        
        if to_expand is None or iteration > 5:
            break
            
        name, d = candidates[0]  # expand the closest
        visited.add(name)
        
        neighbors = graph[0].get(name, [])
        unvisited_neighbors = [n for n in neighbors if n not in visited]
        
        if not unvisited_neighbors:
            print(f"    {name}'s neighbors all visited. Done!")
            break
            
        print(f"    Expanding {name}{memories[name]} (dist={d:.1f}), checking neighbors: {unvisited_neighbors}")
        
        for nbr in unvisited_neighbors:
            visited.add(nbr)
            d_nbr = distance(query, memories[nbr])
            candidates.append((nbr, d_nbr))
            better = "← closer!" if d_nbr < d else ""
            print(f"      Q→{nbr}{memories[nbr]} = {d_nbr:.1f} {better}")
    
    # Final results
    candidates.sort(key=lambda x: x[1])
    print()
    print(f"  ═══════════════════════════════════════════════")
    print(f"  SEARCH COMPLETE!")
    print(f"  ═══════════════════════════════════════════════")
    print()
    print(f"  All candidates found (sorted by distance):")
    for name, d in candidates:
        print(f"    {name}{memories[name]}: {d:.1f}")
    print()
    print(f"  Top {K} results:")
    for name, d in candidates[:K]:
        print(f"    ★ {name}{memories[name]}: {d:.1f}")
    print()
    
    # Count efficiency
    print(f"  Nodes visited: {len(visited)} out of {len(memories)} total")
    print(f"  With brute force: would check all {len(memories)}")
    print(f"  With 1M memories: HNSW checks ~30, brute force checks 1,000,000")
    print()
    print(f"  The key insight: we NEVER looked at A(1,1) — it was far away,")
    print(f"  and no path through the graph led us there. That's the speedup!")


# ═══════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    graph, memories = demo_build()
    demo_search(graph, memories)
