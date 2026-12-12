import math


def is_off_node(position, spacing):
    ratio = float(position / spacing)
    return not math.isclose(ratio, round(ratio), rel_tol=0.0, abs_tol=1e-12)
