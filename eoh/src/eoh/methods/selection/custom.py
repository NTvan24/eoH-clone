import random
import numpy as np
def parent_selection(pop,m,top_k=5):
    valid = [
        ind for ind in pop
        if "objective" in ind
           and ind["objective"] is not None
           and np.all(np.isfinite(ind["objective"]))
    ]

    if len(valid) < 2:
        raise ValueError("Need at least 2 valid individuals")

    if m!=2:

        ranks = [i for i in range(len(pop))]
        probs = [1 / (rank + 1 + len(pop)) for rank in ranks]
        parents = random.choices(pop, weights=probs, k=m)
        return parents
    else:
        k = min(top_k, len(valid))
        top_k_inds = valid[:k]
        # ---------- 4. Generate all pairs ----------
        pairs = []
        distances = []

        for i in range(k):
            for j in range(i + 1, k):
                obj1 = top_k_inds[i]["objective"]
                obj2 = top_k_inds[j]["objective"]

                # Ensure same length (pad with zeros if needed)
                max_len = max(len(obj1), len(obj2))
                if len(obj1) < max_len:
                    obj1 = np.pad(obj1, (0, max_len - len(obj1)))
                if len(obj2) < max_len:
                    obj2 = np.pad(obj2, (0, max_len - len(obj2)))

                # Manhattan distance
                dist = np.sum(np.abs(obj1 - obj2))

                pairs.append((top_k_inds[i], top_k_inds[j]))
                distances.append(dist)
        # ---------- 5. Rank pairs by diversity (descending) ----------
        ranked = sorted(
            zip(distances, pairs),
            key=lambda x: x[0],
            reverse=True
        )

        # ---------- 6. Rank-based stochastic selection ----------
        # Higher diversity → higher probability
        ranks = np.arange(len(ranked), 0, -1)  # [N, N-1, ..., 1]
        probs = 1.0 / ranks
        probs /= probs.sum()

        selected_idx = np.random.choice(len(ranked), p=probs)
        _, selected_pair = ranked[selected_idx]

        return selected_pair
