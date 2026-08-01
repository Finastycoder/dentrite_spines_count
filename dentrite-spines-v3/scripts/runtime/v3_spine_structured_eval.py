"""Structure-aware spine deduplication and evaluation metrics.

Deduplication is deliberately separate from point-evaluation tolerances.  A
candidate is suppressed only when a higher-scoring candidate belongs to the
same dendrite and side, and is close in both refined-head and path-arc space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Iterable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


POINT_TOLERANCES_PX = (3.0, 5.0, 6.5)
DEFAULT_DEDUP_HEAD_DISTANCE_PX = 2.5
DEFAULT_DEDUP_ARC_DISTANCE_PX = 2.5
DEFAULT_CROWDED_DISTANCE_PX = 6.5


@dataclass(frozen=True)
class StructuredSpineCandidate:
    """A scored spine candidate localized relative to a dendrite path."""

    dendrite_id: Hashable
    refined_head: tuple[float, float]
    path_arc_length_px: float
    side: Hashable
    score: float
    candidate_id: Hashable | None = None


@dataclass(frozen=True)
class DeduplicationConfig:
    head_distance_px: float = DEFAULT_DEDUP_HEAD_DISTANCE_PX
    arc_distance_px: float = DEFAULT_DEDUP_ARC_DISTANCE_PX

    def __post_init__(self) -> None:
        if not np.isfinite(self.head_distance_px) or self.head_distance_px < 0:
            raise ValueError("head_distance_px must be finite and non-negative")
        if not np.isfinite(self.arc_distance_px) or self.arc_distance_px < 0:
            raise ValueError("arc_distance_px must be finite and non-negative")


@dataclass(frozen=True)
class PointMatch:
    truth_index: int
    prediction_index: int
    distance_px: float


@dataclass(frozen=True)
class MatchResult:
    matches: tuple[PointMatch, ...]
    unmatched_truth: tuple[int, ...]
    unmatched_predictions: tuple[int, ...]

    @property
    def tp(self) -> int:
        return len(self.matches)

    @property
    def fp(self) -> int:
        return len(self.unmatched_predictions)

    @property
    def fn(self) -> int:
        return len(self.unmatched_truth)


@dataclass(frozen=True)
class PointMetrics:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float

    @classmethod
    def from_counts(cls, tp: int, fp: int, fn: int) -> "PointMetrics":
        precision = _ratio(tp, tp + fp)
        recall = _ratio(tp, tp + fn)
        return cls(
            tp=tp,
            fp=fp,
            fn=fn,
            precision=precision,
            recall=recall,
            f1=_ratio(2.0 * precision * recall, precision + recall),
        )


@dataclass(frozen=True)
class MacroPointMetrics:
    sources: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class CrowdingRecall:
    crowded_truth: int
    crowded_matched: int
    crowded_recall: float
    noncrowded_truth: int
    noncrowded_matched: int
    noncrowded_recall: float


@dataclass(frozen=True)
class StructuredEvaluationItem:
    item_id: Hashable
    source_id: Hashable
    truth_heads: Sequence[Sequence[float]] | np.ndarray
    candidates: Sequence[StructuredSpineCandidate]


@dataclass(frozen=True)
class ItemCountResult:
    item_id: Hashable
    source_id: Hashable
    truth_count: int
    predicted_count: int
    count_error: int
    kept_candidates: tuple[StructuredSpineCandidate, ...]


@dataclass(frozen=True)
class StructuredEvaluationReport:
    point_metrics: dict[float, PointMetrics]
    item_count_mae: float
    item_count_bias: float
    source_macro: dict[float, MacroPointMetrics]
    source_metrics: dict[float, dict[Hashable, PointMetrics]]
    crowding_recall: dict[float, CrowdingRecall]
    items: tuple[ItemCountResult, ...]

    def to_dict(self) -> dict:
        """Return a JSON-ready representation with stable tolerance labels."""

        def label(tolerance: float) -> str:
            return f"{tolerance:g}px"

        return {
            "pointMetrics": {
                label(tolerance): vars(metrics)
                for tolerance, metrics in self.point_metrics.items()
            },
            "itemCount": {
                "items": len(self.items),
                "mae": self.item_count_mae,
                "bias": self.item_count_bias,
            },
            "sourceMacro": {
                label(tolerance): vars(metrics)
                for tolerance, metrics in self.source_macro.items()
            },
            "sourceMetrics": {
                label(tolerance): {
                    str(source): vars(metrics)
                    for source, metrics in per_source.items()
                }
                for tolerance, per_source in self.source_metrics.items()
            },
            "crowdingRecall": {
                label(tolerance): vars(metrics)
                for tolerance, metrics in self.crowding_recall.items()
            },
            "items": [
                {
                    "itemId": item.item_id,
                    "sourceId": item.source_id,
                    "truthCount": item.truth_count,
                    "predictedCount": item.predicted_count,
                    "countError": item.count_error,
                    "keptCandidateIds": [
                        candidate.candidate_id for candidate in item.kept_candidates
                    ],
                }
                for item in self.items
            ],
        }


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _points_array(points: Sequence[Sequence[float]] | np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{name} must have shape (n, 2)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite coordinates")
    return array


def _validate_candidate(candidate: StructuredSpineCandidate) -> np.ndarray:
    head = np.asarray(candidate.refined_head, dtype=np.float64)
    if head.shape != (2,) or not np.all(np.isfinite(head)):
        raise ValueError("candidate refined_head must contain two finite coordinates")
    if not np.isfinite(candidate.path_arc_length_px):
        raise ValueError("candidate path_arc_length_px must be finite")
    if not np.isfinite(candidate.score):
        raise ValueError("candidate score must be finite")
    try:
        hash(candidate.dendrite_id)
        hash(candidate.side)
    except TypeError as exc:
        raise ValueError("candidate dendrite_id and side must be hashable") from exc
    return head


def deduplicate_structured_candidates(
    candidates: Iterable[StructuredSpineCandidate],
    config: DeduplicationConfig = DeduplicationConfig(),
) -> list[StructuredSpineCandidate]:
    """Greedily retain the highest score from each structural duplicate group.

    Opposite-side candidates are never compared for suppression.  Head distance
    alone is insufficient: the path-arc distance must also pass its threshold.
    The returned order is descending score with input order as the tie-breaker.
    """

    candidates = list(candidates)
    heads = [_validate_candidate(candidate) for candidate in candidates]
    order = sorted(range(len(candidates)), key=lambda index: (-candidates[index].score, index))
    kept_indexes: list[int] = []
    cell_size = max(config.head_distance_px, 1.0)
    grid: dict[tuple[Hashable, Hashable, int, int], list[int]] = {}

    for index in order:
        candidate = candidates[index]
        head = heads[index]
        cell_y = int(np.floor(head[0] / cell_size))
        cell_x = int(np.floor(head[1] / cell_size))
        neighbors: list[int] = []
        for delta_y in (-1, 0, 1):
            for delta_x in (-1, 0, 1):
                neighbors.extend(
                    grid.get(
                        (
                            candidate.dendrite_id,
                            candidate.side,
                            cell_y + delta_y,
                            cell_x + delta_x,
                        ),
                        (),
                    )
                )
        duplicate = False
        for kept_index in neighbors:
            kept = candidates[kept_index]
            head_distance = float(np.linalg.norm(heads[index] - heads[kept_index]))
            arc_distance = abs(candidate.path_arc_length_px - kept.path_arc_length_px)
            if (
                head_distance <= config.head_distance_px
                and arc_distance <= config.arc_distance_px
            ):
                duplicate = True
                break
        if not duplicate:
            kept_indexes.append(index)
            grid.setdefault(
                (candidate.dendrite_id, candidate.side, cell_y, cell_x), []
            ).append(index)

    return [candidates[index] for index in kept_indexes]


def match_points_one_to_one(
    truth_heads: Sequence[Sequence[float]] | np.ndarray,
    predicted_heads: Sequence[Sequence[float]] | np.ndarray,
    tolerance_px: float,
) -> MatchResult:
    """Maximum-cardinality, minimum-distance matching within ``tolerance_px``."""

    if not np.isfinite(tolerance_px) or tolerance_px < 0:
        raise ValueError("tolerance_px must be finite and non-negative")
    truth = _points_array(truth_heads, "truth_heads")
    predicted = _points_array(predicted_heads, "predicted_heads")
    if not len(truth) or not len(predicted):
        return MatchResult(
            matches=(),
            unmatched_truth=tuple(range(len(truth))),
            unmatched_predictions=tuple(range(len(predicted))),
        )

    distances = np.linalg.norm(truth[:, None, :] - predicted[None, :, :], axis=2)
    assignment_size = min(len(truth), len(predicted))
    # One invalid edge must cost more than every possible valid edge combined.
    invalid_cost = (tolerance_px + 1.0) * (assignment_size + 1)
    costs = np.where(distances <= tolerance_px, distances, invalid_cost)
    truth_indexes, prediction_indexes = linear_sum_assignment(costs)

    matches = tuple(
        PointMatch(int(truth_index), int(prediction_index), float(distances[truth_index, prediction_index]))
        for truth_index, prediction_index in zip(truth_indexes, prediction_indexes)
        if distances[truth_index, prediction_index] <= tolerance_px
    )
    matched_truth = {match.truth_index for match in matches}
    matched_predictions = {match.prediction_index for match in matches}
    return MatchResult(
        matches=matches,
        unmatched_truth=tuple(index for index in range(len(truth)) if index not in matched_truth),
        unmatched_predictions=tuple(
            index for index in range(len(predicted)) if index not in matched_predictions
        ),
    )


def _crowded_truth_mask(truth: np.ndarray, crowded_distance_px: float) -> np.ndarray:
    if len(truth) < 2:
        return np.zeros(len(truth), dtype=bool)
    distances = np.linalg.norm(truth[:, None, :] - truth[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    return distances.min(axis=1) <= crowded_distance_px


def _macro_metrics(per_source: dict[Hashable, PointMetrics]) -> MacroPointMetrics:
    metrics = list(per_source.values())
    return MacroPointMetrics(
        sources=len(metrics),
        precision=float(np.mean([item.precision for item in metrics])),
        recall=float(np.mean([item.recall for item in metrics])),
        f1=float(np.mean([item.f1 for item in metrics])),
    )


def evaluate_structured_spines(
    items: Iterable[StructuredEvaluationItem],
    *,
    deduplication: DeduplicationConfig = DeduplicationConfig(),
    tolerances_px: Sequence[float] = POINT_TOLERANCES_PX,
    crowded_distance_px: float = DEFAULT_CROWDED_DISTANCE_PX,
) -> StructuredEvaluationReport:
    """Deduplicate structured candidates and calculate requested metrics."""

    items = list(items)
    if not items:
        raise ValueError("at least one evaluation item is required")
    if not np.isfinite(crowded_distance_px) or crowded_distance_px < 0:
        raise ValueError("crowded_distance_px must be finite and non-negative")
    tolerances = tuple(float(value) for value in tolerances_px)
    if not tolerances or len(set(tolerances)) != len(tolerances):
        raise ValueError("tolerances_px must contain unique values")
    if any(not np.isfinite(value) or value < 0 for value in tolerances):
        raise ValueError("tolerances_px must contain finite non-negative values")
    item_ids = [item.item_id for item in items]
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("item_id values must be unique")

    prepared = []
    item_results = []
    for item in items:
        truth = _points_array(item.truth_heads, "truth_heads")
        kept = tuple(deduplicate_structured_candidates(item.candidates, deduplication))
        predicted = _points_array([candidate.refined_head for candidate in kept], "predicted_heads")
        prepared.append((item, truth, predicted, _crowded_truth_mask(truth, crowded_distance_px)))
        item_results.append(
            ItemCountResult(
                item_id=item.item_id,
                source_id=item.source_id,
                truth_count=len(truth),
                predicted_count=len(predicted),
                count_error=len(predicted) - len(truth),
                kept_candidates=kept,
            )
        )

    count_errors = np.asarray([item.count_error for item in item_results], dtype=np.float64)
    point_metrics: dict[float, PointMetrics] = {}
    source_metrics: dict[float, dict[Hashable, PointMetrics]] = {}
    source_macro: dict[float, MacroPointMetrics] = {}
    crowding_recall: dict[float, CrowdingRecall] = {}

    for tolerance in tolerances:
        total_tp = total_fp = total_fn = 0
        source_counts: dict[Hashable, list[int]] = {}
        crowded_truth = crowded_matched = 0
        noncrowded_truth = noncrowded_matched = 0

        for item, truth, predicted, crowded_mask in prepared:
            match = match_points_one_to_one(truth, predicted, tolerance)
            total_tp += match.tp
            total_fp += match.fp
            total_fn += match.fn
            counts = source_counts.setdefault(item.source_id, [0, 0, 0])
            counts[0] += match.tp
            counts[1] += match.fp
            counts[2] += match.fn

            matched_truth = np.zeros(len(truth), dtype=bool)
            if match.matches:
                matched_truth[[pair.truth_index for pair in match.matches]] = True
            crowded_truth += int(crowded_mask.sum())
            crowded_matched += int(np.sum(crowded_mask & matched_truth))
            noncrowded_mask = ~crowded_mask
            noncrowded_truth += int(noncrowded_mask.sum())
            noncrowded_matched += int(np.sum(noncrowded_mask & matched_truth))

        point_metrics[tolerance] = PointMetrics.from_counts(total_tp, total_fp, total_fn)
        per_source = {
            source: PointMetrics.from_counts(*counts)
            for source, counts in source_counts.items()
        }
        source_metrics[tolerance] = per_source
        source_macro[tolerance] = _macro_metrics(per_source)
        crowding_recall[tolerance] = CrowdingRecall(
            crowded_truth=crowded_truth,
            crowded_matched=crowded_matched,
            crowded_recall=_ratio(crowded_matched, crowded_truth),
            noncrowded_truth=noncrowded_truth,
            noncrowded_matched=noncrowded_matched,
            noncrowded_recall=_ratio(noncrowded_matched, noncrowded_truth),
        )

    return StructuredEvaluationReport(
        point_metrics=point_metrics,
        item_count_mae=float(np.mean(np.abs(count_errors))),
        item_count_bias=float(np.mean(count_errors)),
        source_macro=source_macro,
        source_metrics=source_metrics,
        crowding_recall=crowding_recall,
        items=tuple(item_results),
    )


__all__ = [
    "POINT_TOLERANCES_PX",
    "DEFAULT_DEDUP_HEAD_DISTANCE_PX",
    "DEFAULT_DEDUP_ARC_DISTANCE_PX",
    "DEFAULT_CROWDED_DISTANCE_PX",
    "StructuredSpineCandidate",
    "DeduplicationConfig",
    "PointMatch",
    "MatchResult",
    "PointMetrics",
    "MacroPointMetrics",
    "CrowdingRecall",
    "StructuredEvaluationItem",
    "ItemCountResult",
    "StructuredEvaluationReport",
    "deduplicate_structured_candidates",
    "match_points_one_to_one",
    "evaluate_structured_spines",
]
