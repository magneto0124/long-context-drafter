"""Reference page ranking. Input mass is already summed across ranks."""
import math


def select(mass, n, page=64, budget=2047, recent=512, threshold=None):
    if not (0 < len(mass) <= n and 0 <= recent <= budget and page > 0):
        raise ValueError("invalid history or page budget")
    boundary = max(0, (n - recent) // page * page) if recent else n
    eligible = mass[:boundary]
    values = [math.fsum(eligible[j:j + page]) for j in range(0, len(eligible), page)]
    space = budget - (n - boundary)
    if space < 0:
        raise ValueError("aligned recent window exceeds budget")
    total = math.fsum(values)
    goal = threshold * total if threshold is not None else math.inf
    covered = 0.
    ids = []
    for i in sorted(range(len(values)), key=values.__getitem__, reverse=True):
        if space <= 0 or covered >= goal:
            break
        start = i * page
        end = min(start + page, boundary)
        start = max(start, end - space)
        ids.extend(range(start, end))
        covered += math.fsum(eligible[start:end])
        space -= end - start
    ids.sort()
    ids.extend(range(boundary, n))
    return ids, covered / total if total else 1.
