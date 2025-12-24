import heapq
import numpy as np

def population_management(pop, size):
    # ---------- 1. Filter invalid ----------
    pop = [
        ind for ind in pop
        if ind.get("objective") is not None
           and np.all(np.isfinite(ind["objective"]))
    ]

    if not pop:
        return []

    size = min(size, len(pop))

    # ---------- 2. Remove duplicate objectives ----------
    unique_pop = []
    unique_objectives = []

    for ind in pop:
        obj = ind["objective"]
        if not any(np.array_equal(obj, uo) for uo in unique_objectives):
            unique_pop.append(ind)
            unique_objectives.append(obj)

    # ---------- 3. Keep best individuals ----------
    # Smaller fitness is better → use mean objective
    pop_new = heapq.nsmallest(
        size,
        unique_pop,
        key=lambda x: np.mean(x["objective"])
    )

    return pop_new
