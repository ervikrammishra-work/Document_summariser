import re
from collections import Counter
from typing import Iterable


def normalize_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize_text(prediction) == normalize_text(reference))


def token_f1(prediction: str, reference: str) -> float:
    predicted = normalize_text(prediction).split()
    expected = normalize_text(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)
    common = Counter(predicted) & Counter(expected)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def percentile(values: Iterable[float], percentile: float) -> float:
    items = sorted(values)
    if not items:
        return 0.0
    if percentile <= 0:
        return items[0]
    if percentile >= 100:
        return items[-1]
    index = (len(items) - 1) * percentile / 100
    lower = int(index)
    upper = min(lower + 1, len(items) - 1)
    fraction = index - lower
    return items[lower] * (1 - fraction) + items[upper] * fraction
