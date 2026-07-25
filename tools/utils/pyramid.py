"""Feature-pyramid spatial-shapes helper for the SCA tools."""


def build_pyramid_spatial_shapes(feat_h0: int, feat_w0: int, num_levels: int):
    """FPN pyramid where each level halves the previous (clamped to >= 1).

    Returns (pairs, level_start_index, total_hw):
      - pairs: list of (h, w) per level
      - level_start_index: flat start offset of each level in the packed value
      - total_hw: sum of h*w over all levels
    """
    pairs = []
    level_start_index = []
    total_hw = 0
    h, w = feat_h0, feat_w0
    for _ in range(num_levels):
        h, w = max(h, 1), max(w, 1)
        pairs.append((h, w))
        level_start_index.append(total_hw)
        total_hw += h * w
        h //= 2
        w //= 2
    return pairs, level_start_index, total_hw
