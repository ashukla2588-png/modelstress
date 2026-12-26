"""Shared measurement names and observed outcome categories."""

from bisect import bisect_right

SCALARS = ("laplacian_variance", "mean_brightness", "contrast_std", "noise_mad",
           "edge_density", "entropy_bits", "width", "height")
COLOR = tuple(f"{channel}_bin_{index}" for channel in ("red", "green", "blue")
              for index in range(8))
FEATURE_COLUMNS = SCALARS + COLOR
OBSERVED = {"correct", "incorrect", "abstention", "empty_response"}


def histogram(values):
    """Use 16 equal-width bins, including the upper edge in the final bin."""
    if not values:
        return {"count": 0, "edges": [], "counts": []}
    low, high = min(values), max(values)
    if low == high:
        low, high = low - 0.5, high + 0.5
    step = (high - low) / 16
    edges = [low + step * i for i in range(16)] + [high]
    counts = [0] * 16
    for value in values:
        counts[min(15, bisect_right(edges, value) - 1)] += 1
    return {"count": len(values), "edges": edges, "counts": counts}
