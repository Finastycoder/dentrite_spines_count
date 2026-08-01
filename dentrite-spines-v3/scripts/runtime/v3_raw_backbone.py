#!/usr/bin/env python3
"""Dendrite backbone extraction for the raw-first v3 workflow."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree
from skimage.filters import frangi, threshold_otsu
from skimage.morphology import closing, disk, remove_small_objects, skeletonize


PX_PER_UM = 4.8272


@dataclass(frozen=True)
class BackboneConfig:
    px_per_um: float = PX_PER_UM
    background_sigma_px: float = 16.7
    highpass_percentile: float = 99.5
    otsu_factor: float = 0.50
    min_object_px: int = 50
    closing_radius_px: int = 1
    twig_max_um: float = 2.5
    marker_match_max_px: float = 12.0
    min_length_um: float = 20.0
    max_length_um: float = 100.0
    corridor_half_width_um: float = 3.75
    max_median_radius_um: float = 2.5
    max_p90_radius_um: float = 3.5
    max_radius_cv: float = 0.75
    min_straightness: float = 0.20
    max_component_excess_fraction: float = 0.42
    max_corridor_foreground_fraction: float = 0.72
    min_mean_enhanced: float = 0.05
    automatic_vessel_percentile: float = 92.0
    automatic_vessel_sigmas: tuple[float, ...] = (1.0, 2.0, 3.0)
    automatic_min_object_px: int = 50


@dataclass
class BackboneResult:
    status: str
    path: list[tuple[int, int]]
    length_px: float
    length_um: float
    marker_coverage: float
    foreground_fraction: float
    skeleton_pixels: int
    pruned_pixels: int
    note: str = ""


@dataclass
class AutomaticBackboneCandidate:
    """A marker-free dendrite centerline and its image-derived quality metrics."""

    path: list[tuple[int, int]]
    length_px: float
    length_um: float
    corridor: np.ndarray
    quality_score: float
    median_radius_px: float
    p90_radius_px: float
    radius_cv: float
    straightness: float
    corridor_foreground_fraction: float
    mean_enhanced: float
    component_skeleton_pixels: int
    component_excess_fraction: float
    branchpoint_count: int
    note: str = ""


def foreground_mask(inverted: np.ndarray, config: BackboneConfig) -> tuple[np.ndarray, np.ndarray]:
    """Create a sparse neurite mask without lifting negative high-pass background."""
    local_background = gaussian_filter(inverted.astype(np.float32), config.background_sigma_px)
    highpass = np.maximum(inverted.astype(np.float32) - local_background, 0.0)
    scale = float(np.percentile(highpass, config.highpass_percentile))
    enhanced = np.clip(highpass / (scale + 1e-6), 0.0, 1.0)
    try:
        threshold = float(threshold_otsu(enhanced)) * config.otsu_factor
    except ValueError:
        threshold = float(np.percentile(enhanced, 85))
    mask = enhanced > threshold
    mask = remove_small_objects(mask, max_size=max(config.min_object_px - 1, 0))
    if config.closing_radius_px > 0:
        mask = closing(mask, disk(config.closing_radius_px))
    return mask.astype(bool), enhanced.astype(np.float32)


def automatic_foreground_mask(
    inverted: np.ndarray,
    config: BackboneConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Enhance elongated raw-image structures for marker-free inference."""
    vesselness = frangi(
        inverted.astype(np.float32),
        sigmas=config.automatic_vessel_sigmas,
        black_ridges=False,
    ).astype(np.float32)
    threshold = float(np.percentile(vesselness, config.automatic_vessel_percentile))
    mask = vesselness > threshold
    mask = remove_small_objects(
        mask,
        max_size=max(config.automatic_min_object_px - 1, 0),
    )
    if config.closing_radius_px > 0:
        mask = closing(mask, disk(config.closing_radius_px))
    scale = float(np.percentile(vesselness, 99.5))
    enhanced = np.clip(vesselness / (scale + 1e-6), 0.0, 1.0)
    return mask.astype(bool), enhanced.astype(np.float32)


def skeleton_graph(skeleton: np.ndarray) -> nx.Graph:
    ys, xs = np.where(skeleton)
    coords = set(zip(ys.tolist(), xs.tolist()))
    graph = nx.Graph()
    for y, x in coords:
        graph.add_node((y, x))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                neighbor = (y + dy, x + dx)
                if neighbor in coords:
                    graph.add_edge((y, x), neighbor, weight=math.hypot(dy, dx))
    return graph


def _terminal_path(graph: nx.Graph, endpoint: tuple[int, int]) -> tuple[list[tuple[int, int]], float]:
    path = [endpoint]
    previous = None
    current = endpoint
    length = 0.0
    while True:
        neighbors = [node for node in graph.neighbors(current) if node != previous]
        if previous is not None and graph.degree(current) != 2:
            break
        if not neighbors:
            break
        next_node = neighbors[0]
        length += float(graph.edges[current, next_node].get("weight", 1.0))
        path.append(next_node)
        previous, current = current, next_node
    return path, length


def prune_terminal_twigs(graph: nx.Graph, max_length_px: float) -> nx.Graph:
    graph = graph.copy()
    changed = True
    while changed and graph.number_of_nodes() > 1:
        changed = False
        removals: set[tuple[int, int]] = set()
        for endpoint in [node for node in graph.nodes if graph.degree(node) == 1]:
            if endpoint in removals or endpoint not in graph:
                continue
            path, length = _terminal_path(graph, endpoint)
            if length <= max_length_px and len(path) > 1:
                removals.update(path[:-1])
        if removals:
            graph.remove_nodes_from(removals)
            graph.remove_nodes_from(list(nx.isolates(graph)))
            changed = True
    return graph


def _path_length(graph: nx.Graph, path: list[tuple[int, int]]) -> float:
    return float(
        sum(graph.edges[path[i], path[i + 1]].get("weight", 1.0) for i in range(len(path) - 1))
    )


def marker_guided_backbone(
    inverted: np.ndarray,
    marker_points: np.ndarray,
    config: BackboneConfig = BackboneConfig(),
) -> BackboneResult:
    """Validate backbone extraction on a marker-defined dendrite crop.

    Marker coordinates are used only to choose and trim the validation path;
    foreground segmentation and path length come from the unmarked raw image.
    """
    marker_points = np.asarray(marker_points, dtype=np.float32).reshape((-1, 2))
    mask, _ = foreground_mask(inverted, config)
    skeleton = skeletonize(mask)
    graph = skeleton_graph(skeleton)
    if graph.number_of_nodes() < 2 or len(marker_points) < 2:
        return BackboneResult(
            status="no_skeleton",
            path=[],
            length_px=0.0,
            length_um=0.0,
            marker_coverage=0.0,
            foreground_fraction=float(mask.mean()),
            skeleton_pixels=int(skeleton.sum()),
            pruned_pixels=0,
        )

    components = list(nx.connected_components(graph))
    all_nodes = np.asarray(list(graph.nodes), dtype=np.float32)
    all_node_list = list(graph.nodes)
    nearest_distance, nearest_index = cKDTree(all_nodes).query(marker_points, k=1)
    node_to_component: dict[tuple[int, int], int] = {}
    for component_index, component in enumerate(components):
        for node in component:
            node_to_component[node] = component_index
    votes = np.zeros(len(components), dtype=np.int32)
    for distance, node_index in zip(nearest_distance, nearest_index):
        if distance <= config.marker_match_max_px:
            votes[node_to_component[all_node_list[int(node_index)]]] += 1
    if int(votes.max(initial=0)) == 0:
        return BackboneResult(
            status="no_marker_component",
            path=[],
            length_px=0.0,
            length_um=0.0,
            marker_coverage=0.0,
            foreground_fraction=float(mask.mean()),
            skeleton_pixels=int(skeleton.sum()),
            pruned_pixels=0,
        )
    selected_component = components[int(np.argmax(votes))]
    component_graph = graph.subgraph(selected_component).copy()
    pruned = prune_terminal_twigs(
        component_graph,
        max_length_px=config.twig_max_um * config.px_per_um,
    )
    if pruned.number_of_nodes() < 2:
        pruned = component_graph

    pruned_nodes = np.asarray(list(pruned.nodes), dtype=np.float32)
    pruned_node_list = list(pruned.nodes)
    marker_distance, marker_node_index = cKDTree(pruned_nodes).query(marker_points, k=1)
    covered = marker_distance <= config.marker_match_max_px
    marker_nodes = list(
        dict.fromkeys(
            pruned_node_list[int(index)]
            for index, is_covered in zip(marker_node_index, covered)
            if is_covered
        )
    )
    if len(marker_nodes) < 2:
        return BackboneResult(
            status="low_marker_coverage",
            path=[],
            length_px=0.0,
            length_um=0.0,
            marker_coverage=float(covered.mean()) if len(covered) else 0.0,
            foreground_fraction=float(mask.mean()),
            skeleton_pixels=int(skeleton.sum()),
            pruned_pixels=pruned.number_of_nodes(),
        )

    best_distance = -1.0
    best_pair: tuple[tuple[int, int], tuple[int, int]] | None = None
    marker_node_set = set(marker_nodes)
    for source in marker_nodes:
        distances = nx.single_source_dijkstra_path_length(pruned, source, weight="weight")
        for target in marker_node_set:
            distance = distances.get(target)
            if distance is not None and distance > best_distance:
                best_distance = float(distance)
                best_pair = (source, target)
    if best_pair is None:
        return BackboneResult(
            status="no_marker_path",
            path=[],
            length_px=0.0,
            length_um=0.0,
            marker_coverage=float(covered.mean()),
            foreground_fraction=float(mask.mean()),
            skeleton_pixels=int(skeleton.sum()),
            pruned_pixels=pruned.number_of_nodes(),
        )
    path = nx.shortest_path(pruned, best_pair[0], best_pair[1], weight="weight")
    length_px = _path_length(pruned, path)
    return BackboneResult(
        status="ok",
        path=path,
        length_px=length_px,
        length_um=length_px / config.px_per_um,
        marker_coverage=float(covered.mean()),
        foreground_fraction=float(mask.mean()),
        skeleton_pixels=int(skeleton.sum()),
        pruned_pixels=pruned.number_of_nodes(),
    )


def path_corridor_mask(
    shape: tuple[int, int],
    path: list[tuple[int, int]],
    half_width_px: int,
) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for first, second in zip(path, path[1:]):
        cv2.line(mask, (first[1], first[0]), (second[1], second[0]), color=1, thickness=1)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * half_width_px + 1, 2 * half_width_px + 1),
    )
    return cv2.dilate(mask, kernel).astype(bool)


def _path_segments_in_length_range(
    graph: nx.Graph,
    path: list[tuple[int, int]],
    min_length_px: float,
    max_length_px: float,
) -> list[list[tuple[int, int]]]:
    """Split a linear path into non-overlapping segments within physical limits."""
    if len(path) < 2 or min_length_px <= 0 or max_length_px < min_length_px:
        return []
    edge_lengths = np.asarray(
        [float(graph.edges[a, b].get("weight", 1.0)) for a, b in zip(path, path[1:])],
        dtype=np.float64,
    )
    cumulative = np.concatenate(([0.0], np.cumsum(edge_lengths)))
    segments: list[list[tuple[int, int]]] = []
    start = 0
    last = len(path) - 1
    while start < last:
        remaining = float(cumulative[last] - cumulative[start])
        if remaining < min_length_px:
            break
        if remaining <= max_length_px:
            end = last
        else:
            end = int(np.searchsorted(cumulative, cumulative[start] + max_length_px, side="right") - 1)
            if end <= start:
                break
        segment_length = float(cumulative[end] - cumulative[start])
        if min_length_px <= segment_length <= max_length_px:
            segments.append(path[start : end + 1])
        start = end
    return segments


def _component_diameter_path(graph: nx.Graph) -> list[tuple[int, int]]:
    """Return a stable longest trunk while ignoring short side branches."""
    if graph.number_of_nodes() < 2:
        return []
    tree = nx.minimum_spanning_tree(graph, weight="weight")
    seed = min(tree.nodes)
    distances = nx.single_source_dijkstra_path_length(tree, seed, weight="weight")
    first = max(distances, key=distances.get)
    distances = nx.single_source_dijkstra_path_length(tree, first, weight="weight")
    second = max(distances, key=distances.get)
    return nx.shortest_path(tree, first, second, weight="weight")


def _candidate_quality(
    path: list[tuple[int, int]],
    length_px: float,
    mask: np.ndarray,
    enhanced: np.ndarray,
    radius_map: np.ndarray,
    component_graph: nx.Graph,
    component_backbone_pixels: int,
    corridor: np.ndarray,
    config: BackboneConfig,
) -> AutomaticBackboneCandidate | None:
    coords = np.asarray(path, dtype=np.int32)
    radii = radius_map[coords[:, 0], coords[:, 1]].astype(np.float64)
    median_radius_px = float(np.median(radii))
    p90_radius_px = float(np.percentile(radii, 90))
    radius_cv = float(np.std(radii) / max(float(np.mean(radii)), 1e-6))
    chord_px = float(np.linalg.norm(coords[-1].astype(np.float64) - coords[0].astype(np.float64)))
    straightness = float(np.clip(chord_px / max(length_px, 1e-6), 0.0, 1.0))
    foreground_fraction = float(mask[corridor].mean()) if corridor.any() else 1.0
    mean_enhanced = float(enhanced[coords[:, 0], coords[:, 1]].mean())
    component_pixels = component_graph.number_of_nodes()
    # Compare the component to its complete linear centerline, not a bounded
    # output segment. A long, otherwise clean dendrite may be split into
    # several 20-100 um candidates and should not look topologically complex
    # merely because the current candidate is only one of those segments.
    component_excess = max(
        0.0,
        1.0 - component_backbone_pixels / max(component_pixels, 1),
    )
    branchpoints = sum(1 for node in component_graph if component_graph.degree(node) > 2)

    max_median_radius_px = config.max_median_radius_um * config.px_per_um
    max_p90_radius_px = config.max_p90_radius_um * config.px_per_um
    if (
        median_radius_px > max_median_radius_px
        or p90_radius_px > max_p90_radius_px
        or radius_cv > config.max_radius_cv
        or straightness < config.min_straightness
        or component_excess > config.max_component_excess_fraction
        or foreground_fraction > config.max_corridor_foreground_fraction
        or mean_enhanced < config.min_mean_enhanced
    ):
        return None

    width_score = 1.0 - median_radius_px / max(max_median_radius_px, 1e-6)
    uniformity_score = 1.0 - radius_cv / max(config.max_radius_cv, 1e-6)
    shape_score = (straightness - config.min_straightness) / max(1.0 - config.min_straightness, 1e-6)
    sparsity_score = 1.0 - foreground_fraction / max(config.max_corridor_foreground_fraction, 1e-6)
    contrast_score = min(1.0, mean_enhanced / max(4.0 * config.min_mean_enhanced, 1e-6))
    topology_score = 1.0 - component_excess / max(config.max_component_excess_fraction, 1e-6)
    quality_score = float(
        np.clip(
            0.20 * width_score
            + 0.15 * uniformity_score
            + 0.15 * shape_score
            + 0.15 * sparsity_score
            + 0.20 * contrast_score
            + 0.15 * topology_score,
            0.0,
            1.0,
        )
    )
    return AutomaticBackboneCandidate(
        path=path,
        length_px=length_px,
        length_um=length_px / config.px_per_um,
        corridor=corridor,
        quality_score=quality_score,
        median_radius_px=median_radius_px,
        p90_radius_px=p90_radius_px,
        radius_cv=radius_cv,
        straightness=straightness,
        corridor_foreground_fraction=foreground_fraction,
        mean_enhanced=mean_enhanced,
        component_skeleton_pixels=component_pixels,
        component_excess_fraction=component_excess,
        branchpoint_count=branchpoints,
    )


def automatic_backbone_candidates(
    inverted: np.ndarray,
    config: BackboneConfig = BackboneConfig(),
) -> list[AutomaticBackboneCandidate]:
    """Extract dendrite backbone candidates without annotations or sample metadata.

    Candidates come from isolated, pruned skeleton components with exactly two
    terminal ends. Width, topology, shape, foreground occupancy, and contrast
    gates remove soma-like, bundled, crossing, and noisy structures.
    """
    inverted = np.asarray(inverted)
    if inverted.ndim != 2:
        raise ValueError("inverted must be a two-dimensional grayscale image")
    if config.px_per_um <= 0:
        raise ValueError("px_per_um must be positive")

    skeleton_mask, _ = automatic_foreground_mask(inverted, config)
    quality_mask, quality_enhanced = foreground_mask(inverted, config)
    skeleton = skeletonize(skeleton_mask)
    graph = prune_terminal_twigs(
        skeleton_graph(skeleton),
        max_length_px=config.twig_max_um * config.px_per_um,
    )
    if graph.number_of_nodes() < 2:
        return []

    min_length_px = config.min_length_um * config.px_per_um
    max_length_px = config.max_length_um * config.px_per_um
    if min_length_px <= 0 or max_length_px < min_length_px:
        raise ValueError("length limits must satisfy 0 < min_length_um <= max_length_um")
    corridor_half_width_px = max(1, int(round(config.corridor_half_width_um * config.px_per_um)))
    radius_map = distance_transform_edt(quality_mask)
    candidates: list[AutomaticBackboneCandidate] = []

    components = sorted(nx.connected_components(graph), key=lambda nodes: min(nodes))
    for nodes in components:
        component_graph = graph.subgraph(nodes).copy()
        path = _component_diameter_path(component_graph)
        if len(path) < 2:
            continue
        for segment in _path_segments_in_length_range(
            component_graph,
            path,
            min_length_px=min_length_px,
            max_length_px=max_length_px,
        ):
            length_px = _path_length(component_graph, segment)
            corridor = path_corridor_mask(inverted.shape, segment, corridor_half_width_px)
            candidate = _candidate_quality(
                path=segment,
                length_px=length_px,
                mask=quality_mask,
                enhanced=quality_enhanced,
                radius_map=radius_map,
                component_graph=component_graph,
                component_backbone_pixels=len(path),
                corridor=corridor,
                config=config,
            )
            if candidate is not None:
                candidates.append(candidate)

    candidates.sort(key=lambda candidate: (-candidate.quality_score, -candidate.length_px, candidate.path[0]))
    return candidates
