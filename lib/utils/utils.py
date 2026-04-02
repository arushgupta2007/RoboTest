import numpy as np
from datetime import timedelta


def format_short_timedelta(td: timedelta):
    seconds = int(td.total_seconds())
    periods = [
        ("mon", 60 * 60 * 24 * 30),
        ("d", 60 * 60 * 24),
        ("h", 60 * 60),
        ("m", 60),
        ("s", 1),
    ]

    for label, count in periods:
        if seconds >= count:
            val = seconds // count
            return f"{val}{label}"
    return "0s"


def calculate_sigmoid_score(series, k, midpoint):
    return 100 / (1 + np.exp(-k * (series - midpoint)))
