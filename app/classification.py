"""Sparse two-layer voxel classification over occlusion-view pool vectors.

The annotation frontend keeps predicted labels loaded for one occlusion view.
When the operator switches to another view of the *same* frame, only the
queried voxels' labels have to be refreshed -- this module implements the
inference behind ``POST /views/{view_id}/classify`` and the label-patch flow
used to update previously loaded labels in place.

Design constraints (mapped to the implementation below)
--------------------------------------------------------
* Inputs are the **existing max-pooling vectors** already stored per
  non-empty voxel on a :class:`~app.core.View`; points / raw features are
  never re-read.
* Every convolution is local: a center voxel plus its face neighbours
  (``2*D + 1`` directions, each with its own matrix).  An empty /
  out-of-frame neighbour contributes the zero vector -- it is never padded
  with state.
* Layer 1 is followed by ReLU; layer 2 keeps raw logits and takes
  ``argmax`` so an exact score tie resolves to the **smallest class index**.
* Inference is lazy and query-scoped.  Only voxel coordinates inside the
  queried outputs' two-layer support (Manhattan distance <= 2) are ever
  resolved through the view's delta chain; ``View.resolved_voxel_states``
  (the whole-frame walk) is never called and no frame-sized tensor is built.
* A patch between two views reuses a convolution output whenever the
  non-empty voxel *positions* and their pooled vectors feeding that output
  are identical in both views.  Neighbours outside the query list still
  participate normally -- the support set, not the query list, defines the
  receptive field.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .core import APIError, Frame, View

# --------------------------------------------------------------------------- #
# Direction bookkeeping
# --------------------------------------------------------------------------- #
_AXIS_LETTERS = ("x", "y", "z", "w")


def direction_offsets(dim: int) -> list[tuple[int, ...]]:
    """Canonical direction order: center, then axis 0 +/-, axis 1 +/-, ..."""
    offsets: list[tuple[int, ...]] = [tuple(0 for _ in range(dim))]
    for axis in range(dim):
        for sign in (1, -1):
            off = [0] * dim
            off[axis] = sign
            offsets.append(tuple(off))
    return offsets


def _axis_name(axis: int) -> str:
    return _AXIS_LETTERS[axis] if axis < len(_AXIS_LETTERS) else f"axis{axis}"


def direction_key_map(dim: int) -> dict[str, tuple[int, ...]]:
    """Every accepted JSON direction key -> grid offset for this dimension."""
    keys: dict[str, tuple[int, ...]] = {
        "center": tuple(0 for _ in range(dim)),
        "centre": tuple(0 for _ in range(dim)),
        "self": tuple(0 for _ in range(dim)),
        "c": tuple(0 for _ in range(dim)),
        "0": tuple(0 for _ in range(dim)),
        "origin": tuple(0 for _ in range(dim)),
    }
    for axis in range(dim):
        name = _axis_name(axis)
        plus, minus = [], []
        for token in (name, f"axis{axis}", f"axis_{axis}"):
            plus += [
                f"{token}+", f"+{token}", f"p{token}", f"{token}_plus",
                f"plus_{token}", f"positive_{token}", f"{token}_positive",
            ]
            minus += [
                f"{token}-", f"-{token}", f"n{token}", f"{token}_minus",
                f"minus_{token}", f"negative_{token}", f"{token}_negative",
            ]
        zero = [0] * dim
        for key in set(plus):
            off = zero.copy()
            off[axis] = 1
            keys[key] = tuple(off)
        for key in set(minus):
            off = zero.copy()
            off[axis] = -1
            keys[key] = tuple(off)
        # Compact forms xp / xn (and x_pos / x_neg style is covered above).
        pos_off = zero.copy()
        pos_off[axis] = 1
        neg_off = zero.copy()
        neg_off[axis] = -1
        keys[f"{name}p"] = tuple(pos_off)
        keys[f"{name}n"] = tuple(neg_off)
        keys[f"{name}_p"] = tuple(pos_off)
        keys[f"{name}_n"] = tuple(neg_off)
    return keys


def _shift(coord: tuple[int, ...], offset: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(c + d for c, d in zip(coord, offset))


# --------------------------------------------------------------------------- #
# Weight parsing
# --------------------------------------------------------------------------- #
LAYER1_KEYS = (
    "layer1", "layer_1", "weights1", "weights_1", "w1", "conv1",
    "first_layer", "first",
)
LAYER2_KEYS = (
    "layer2", "layer_2", "weights2", "weights_2", "w2", "conv2",
    "second_layer", "second",
)
WRAPPER_KEYS = ("weights", "conv_weights", "convolutions")
QUERY_KEYS = (
    "voxel_coords", "voxelCoords", "query_voxel_coords", "query_coords",
    "queries", "query_voxels", "coords", "coordinates", "voxels",
)
COMPARE_VIEW_KEYS = (
    "compare_view_id", "compare_view", "compare_view_id", "target_view_id",
    "target_view", "new_view_id", "other_view_id", "to_view_id", "to_view",
)


@dataclass(frozen=True)
class ConvWeights:
    """Validated two-layer direction-specific convolution weights."""

    dim: int
    offsets: list[tuple[int, ...]]
    layer1: list[np.ndarray]                 # one [C_in, C_hid] per direction
    layer2: list[np.ndarray]                 # one [C_hid, C_out] per direction
    in_channels: int
    hidden_channels: int
    num_classes: int

    def summary(self) -> dict[str, Any]:
        return {
            "directions": len(self.offsets),
            "direction_order": [_offset_name(o) for o in self.offsets],
            "layer1_matrix_shape": [self.in_channels, self.hidden_channels],
            "layer2_matrix_shape": [self.hidden_channels, self.num_classes],
        }


def _offset_name(offset: tuple[int, ...]) -> str:
    if all(d == 0 for d in offset):
        return "center"
    axis = next(i for i, d in enumerate(offset) if d != 0)
    sign = "+" if offset[axis] == 1 else "-"
    return f"{_axis_name(axis)}{sign}"


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _as_matrix(raw: Any, where: str) -> np.ndarray:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise APIError(
            422, "INVALID_WEIGHT_MATRIX",
            f"{where} must be a non-empty list of numeric rows",
        )
    rows: list[list[float]] = []
    width: Optional[int] = None
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or not row:
            raise APIError(
                422, "INVALID_WEIGHT_MATRIX",
                f"{where} row {i} must be a non-empty list of numbers",
            )
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise APIError(
                422, "INVALID_WEIGHT_MATRIX",
                f"{where} has ragged rows: row {i} length {len(row)} != {width}",
            )
        for x in row:
            if not _is_number(x):
                raise APIError(
                    422, "INVALID_WEIGHT_MATRIX",
                    f"{where} contains a non-numeric value {x!r}",
                )
        rows.append([float(x) for x in row])
    mat = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(mat)):
        raise APIError(
            422, "INVALID_WEIGHT_MATRIX",
            f"{where} contains NaN/Infinity; finite weights are required",
        )
    return mat


def _looks_like_matrix(raw: Any) -> bool:
    return (
        isinstance(raw, (list, tuple))
        and bool(raw)
        and all(isinstance(r, (list, tuple)) and r for r in raw)
        and all(_is_number(x) for r in raw for x in r)
    )


def _parse_layer_weights(
    raw: Any,
    layer_name: str,
    dim: int,
    key_map: dict[str, tuple[int, ...]],
) -> list[np.ndarray]:
    """Return one matrix per canonical direction (missing directions = zero)."""
    offsets = direction_offsets(dim)
    matrices: dict[tuple[int, ...], np.ndarray] = {}

    if isinstance(raw, dict):
        for key, value in raw.items():
            norm = str(key).strip().lower().replace(" ", "")
            offset = key_map.get(norm)
            if offset is None:
                raise APIError(
                    422, "DIRECTION_KEY_UNKNOWN",
                    f"{layer_name}: unknown direction key {key!r}",
                    {
                        "received": key,
                        "allowed_direction_keys": sorted(key_map.keys()),
                    },
                )
            if offset in matrices:
                raise APIError(
                    422, "DUPLICATE_DIRECTION",
                    f"{layer_name}: direction {_offset_name(offset)} specified twice",
                )
            matrices[offset] = _as_matrix(value, f"{layer_name}.{key}")
    elif isinstance(raw, (list, tuple)):
        if _looks_like_matrix(raw):
            # One shared matrix broadcast to every direction.
            shared = _as_matrix(raw, layer_name)
            matrices = {off: shared.copy() for off in offsets}
        else:
            # Positional list aligned with the canonical direction order.
            if len(raw) != len(offsets):
                raise APIError(
                    422, "WEIGHT_SHAPE_MISMATCH",
                    f"{layer_name}: directional list has {len(raw)} matrices but "
                    f"dim={dim} requires {len(offsets)} (center + {2 * dim} faces)",
                    {"received": len(raw), "expected": len(offsets)},
                )
            for off, value in zip(offsets, raw):
                matrices[off] = _as_matrix(value, f"{layer_name}[{_offset_name(off)}]")
    else:
        raise APIError(
            422, "INVALID_WEIGHT_MATRIX",
            f"{layer_name} weights must be an object, a list of matrices or "
            "one shared matrix",
        )

    if not matrices:
        raise APIError(
            422, "MISSING_LAYER_WEIGHTS",
            f"{layer_name} specifies no direction matrices",
        )

    shapes = {m.shape for m in matrices.values()}
    if len(shapes) != 1:
        raise APIError(
            422, "WEIGHT_SHAPE_MISMATCH",
            f"{layer_name}: every direction matrix must share one shape, "
            f"got shapes {sorted((r, c) for r, c in shapes)}",
        )
    rows, cols = next(iter(shapes))
    ordered = [
        matrices.pop(off) if off in matrices else np.zeros((rows, cols), dtype=np.float64)
        for off in offsets
    ]
    return ordered


def _find_key(payload: dict[str, Any], wrapper: Optional[dict[str, Any]], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in payload and payload[key] is not None:
            return payload[key]
    if wrapper is not None:
        for key in keys:
            if key in wrapper and wrapper[key] is not None:
                return wrapper[key]
    return None


def parse_conv_weights(payload: dict[str, Any], frame: Frame) -> ConvWeights:
    """Validate the two weight layers against the frame's channel count."""
    dim = frame.coord_dim
    key_map = direction_key_map(dim)

    wrapper: Optional[dict[str, Any]] = None
    for key in WRAPPER_KEYS:
        nested = payload.get(key)
        if isinstance(nested, dict):
            wrapper = nested
            break

    layers_list = payload.get("layers")
    if isinstance(layers_list, list) and len(layers_list) == 2:
        raw1, raw2 = layers_list
    else:
        raw1 = _find_key(payload, wrapper, LAYER1_KEYS)
        raw2 = _find_key(payload, wrapper, LAYER2_KEYS)

    if raw1 is None or raw2 is None:
        raise APIError(
            422, "MISSING_LAYER_WEIGHTS",
            "both layer1 and layer2 convolution weights are required "
            "(each an object of direction matrices, a list of 2*D+1 matrices "
            "or one shared matrix)",
        )

    layer1 = _parse_layer_weights(raw1, "layer1", dim, key_map)
    layer2 = _parse_layer_weights(raw2, "layer2", dim, key_map)

    in_channels, hidden_channels = layer1[0].shape
    hidden2, num_classes = layer2[0].shape
    if in_channels != frame.channels:
        raise APIError(
            422, "WEIGHT_SHAPE_MISMATCH",
            f"layer1 matrices take {in_channels} input channels but the frame "
            f"pool vectors have {frame.channels} channels",
            {"weight_input_channels": in_channels, "frame_channels": frame.channels},
        )
    if hidden2 != hidden_channels:
        raise APIError(
            422, "WEIGHT_SHAPE_MISMATCH",
            f"layer2 matrices take {hidden2} input channels but layer1 emits "
            f"{hidden_channels} hidden channels",
            {"layer1_output": hidden_channels, "layer2_input": hidden2},
        )
    if num_classes < 1:  # pragma: no cover - guarded by non-empty row parsing
        raise APIError(422, "WEIGHT_SHAPE_MISMATCH", "layer2 must emit >= 1 class")

    return ConvWeights(
        dim=dim,
        offsets=direction_offsets(dim),
        layer1=layer1,
        layer2=layer2,
        in_channels=int(in_channels),
        hidden_channels=int(hidden_channels),
        num_classes=int(num_classes),
    )


# --------------------------------------------------------------------------- #
# Query coordinate parsing
# --------------------------------------------------------------------------- #
def parse_query_coords(payload: dict[str, Any], frame: Frame) -> list[tuple[int, ...]]:
    raw = None
    for key in QUERY_KEYS:
        if key in payload and payload[key] is not None:
            raw = payload[key]
            break
    if raw is None:
        raise APIError(
            422, "QUERY_REQUIRED",
            "voxel_coords with the 3-D voxel coordinates to classify is required",
        )
    if not isinstance(raw, (list, tuple)) or not raw:
        raise APIError(
            422, "QUERY_REQUIRED",
            "voxel_coords must be a non-empty list of voxel coordinates",
        )

    dim = frame.coord_dim
    coords: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    duplicates = 0
    for i, item in enumerate(raw):
        # Tolerate [{"voxel_coord": [...]}, ...] row objects.
        if isinstance(item, dict):
            parsed_item = None
            for sub in ("voxel_coord", "voxelCoord", "coord", "coords", "coordinate"):
                if item.get(sub) is not None:
                    parsed_item = item[sub]
                    break
            if parsed_item is None:
                raise APIError(
                    422, "INVALID_QUERY_COORD",
                    f"voxel_coords[{i}] object needs a voxel_coord/coord field",
                )
            item = parsed_item

        if isinstance(item, str):
            text = item.strip().strip("[]()")
            parts = [p for p in text.replace(";", ",").replace(" ", ",").split(",") if p]
            try:
                item = [int(p) for p in parts]
            except ValueError:
                raise APIError(
                    422, "INVALID_QUERY_COORD",
                    f"voxel_coords[{i}]={item!r} contains non-integer values",
                )
        if not isinstance(item, (list, tuple)):
            raise APIError(
                422, "INVALID_QUERY_COORD",
                f"voxel_coords[{i}] must be a list of {dim} integers",
                {"value": item},
            )
        if len(item) != dim:
            raise APIError(
                422, "QUERY_COORD_DIM_MISMATCH",
                f"voxel_coords[{i}] has dimension {len(item)}, expected {dim}",
                {"received": len(item), "expected": dim},
            )
        coord: list[int] = []
        for x in item:
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise APIError(
                    422, "INVALID_QUERY_COORD",
                    f"voxel_coords[{i}] contains non-integer value {x!r}",
                )
            if isinstance(x, float) and not x.is_integer():
                raise APIError(
                    422, "INVALID_QUERY_COORD",
                    f"voxel_coords[{i}] contains non-integer value {x!r}",
                )
            coord.append(int(x))
        tup = tuple(coord)
        if tup in seen:
            duplicates += 1
            continue
        seen.add(tup)
        coords.append(tup)

    return coords


def parse_compare_ref(payload: dict[str, Any]) -> Any:
    for key in COMPARE_VIEW_KEYS:
        if key in payload and payload[key] is not None:
            return payload[key]
    return None


# --------------------------------------------------------------------------- #
# Lazy, query-scoped view features
# --------------------------------------------------------------------------- #
class ViewFeatures:
    """Resolves pooled vectors on demand and memoizes every lookup.

    Only coordinates explicitly requested through :meth:`resolve` are ever
    read from the view's delta chain, so inference cost is proportional to
    the queried support set -- never to the frame's voxel count.
    """

    def __init__(self, view: View, channels: int, hidden_channels: int) -> None:
        self.view = view
        self.frame = view.frame
        self.zero = np.zeros(channels, dtype=np.float64)
        self.zero_hidden = np.zeros(hidden_channels, dtype=np.float64)
        self._vector_cache: dict[tuple[int, ...], tuple[np.ndarray, str]] = {}
        self._hidden_cache: dict[tuple[int, ...], np.ndarray] = {}
        # Instrumentation proving the query-scoped resolution.
        self.state_lookups = 0
        self.vector_cache_hits = 0
        self.hidden_evaluations = 0
        self.hidden_cache_hits = 0

    def resolve(self, coord: tuple[int, ...]) -> tuple[np.ndarray, str]:
        """Return ``(pool_vector, state)`` where state is one of...

        ``"nonempty"``, ``"empty"`` (frame voxel with no visible point) or
        ``"missing"`` (coordinate that is not a voxel of this frame).
        """
        cached = self._vector_cache.get(coord)
        if cached is not None:
            self.vector_cache_hits += 1
            return cached
        vidx = self.frame.coord_to_vidx.get(coord)
        if vidx is None:
            entry = (self.zero, "missing")
        else:
            # The only per-voxel state access used by inference; the
            # whole-frame resolved_voxel_states() walk is intentionally avoided.
            values, winners, _src = self.view.get_voxel_state(vidx)
            self.state_lookups += 1
            if winners[0] < 0:
                entry = (self.zero, "empty")
            else:
                entry = (np.asarray(values, dtype=np.float64), "nonempty")
        self._vector_cache[coord] = entry
        return entry

    def hidden(self, coord: tuple[int, ...], weights: ConvWeights) -> np.ndarray:
        """Layer-1 ReLU output at ``coord``; zero when the voxel is empty."""
        _vec, state = self.resolve(coord)
        if state != "nonempty":
            # Layer 1 is only evaluated at non-empty voxels.
            return self.zero_hidden
        cached = self._hidden_cache.get(coord)
        if cached is not None:
            self.hidden_cache_hits += 1
            return cached

        acc = np.zeros(weights.hidden_channels, dtype=np.float64)
        for offset, matrix in zip(weights.offsets, weights.layer1):
            neighbour, nstate = self.resolve(_shift(coord, offset))
            if nstate == "nonempty":
                # Empty / missing neighbours contribute nothing.
                acc += neighbour @ matrix
        np.maximum(acc, 0.0, out=acc)  # ReLU only after the first layer.
        self._hidden_cache[coord] = acc
        self.hidden_evaluations += 1
        return acc


def support_coords(
    center: tuple[int, ...], offsets: list[tuple[int, ...]]
) -> list[tuple[int, ...]]:
    """All coordinates within Manhattan distance <= 2 of ``center``."""
    first_layer = {_shift(center, off) for off in offsets}
    support = set(first_layer)
    for coord in first_layer:
        for off in offsets:
            support.add(_shift(coord, off))
    return sorted(support)


def support_signature(
    features: ViewFeatures, center: tuple[int, ...], weights: ConvWeights
) -> tuple[tuple[tuple[int, ...], tuple[float, ...]], ...]:
    """Exact fingerprint of every pooled vector feeding one output.

    Two views with equal signatures have identical non-empty voxel positions
    *and* identical pool vectors across the whole two-layer receptive field,
    so the convolutions for that output are redundant and may be skipped.
    """
    entries: list[tuple[tuple[int, ...], tuple[float, ...]]] = []
    for coord in support_coords(center, weights.offsets):
        vector, state = features.resolve(coord)
        if state == "nonempty":
            entries.append((coord, tuple(float(x) for x in vector)))
    return tuple(entries)


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #
@dataclass
class LabelOutput:
    coord: tuple[int, ...]
    label: int
    logits: list[float]


@dataclass
class ClassificationResult:
    view: View
    weights: ConvWeights
    query_coords: list[tuple[int, ...]]
    labels: dict[tuple[int, ...], Optional[LabelOutput]]
    empty_coords: list[tuple[int, ...]]
    missing_coords: list[tuple[int, ...]]
    features: ViewFeatures
    convolution_outputs: int = 0

    def stats(self) -> dict[str, int]:
        support_size = len(support_coords(self.query_coords[0], self.weights.offsets)) \
            if self.query_coords else 0
        return {
            "query_count": len(self.query_coords),
            "convolution_outputs_computed": self.convolution_outputs,
            "voxel_state_lookups": self.features.state_lookups,
            "layer1_hidden_evaluations": self.features.hidden_evaluations,
            "layer1_cache_hits": self.features.hidden_cache_hits,
            "pool_vector_cache_hits": self.features.vector_cache_hits,
            "support_positions_per_output": support_size,
            "skipped_outputs": 0,
        }


@dataclass
class PatchEntry:
    kind: str                                # added | changed | removed
    coord: tuple[int, ...]
    old_label: Optional[int] = None
    new_label: Optional[int] = None
    old_logits: Optional[list[float]] = None
    new_logits: Optional[list[float]] = None


@dataclass
class PatchResult:
    from_view: View
    to_view: View
    weights: ConvWeights
    query_coords: list[tuple[int, ...]]
    from_labels: dict[tuple[int, ...], Optional[LabelOutput]]
    to_labels: dict[tuple[int, ...], Optional[LabelOutput]]
    entries: list[PatchEntry]
    unchanged_coords: list[tuple[int, ...]]
    skipped_coords: list[tuple[int, ...]]
    from_features: ViewFeatures
    to_features: ViewFeatures
    convolution_outputs: int
    replay_matches_direct: bool


# --------------------------------------------------------------------------- #
# Forward inference
# --------------------------------------------------------------------------- #
def _forward_output(
    features: ViewFeatures, center: tuple[int, ...], weights: ConvWeights
) -> LabelOutput:
    """Two-layer sparse convolution for one non-empty output voxel."""
    logits = np.zeros(weights.num_classes, dtype=np.float64)
    for offset, matrix in zip(weights.offsets, weights.layer2):
        # Empty neighbour positions carry no layer-1 output (zero vector).
        hidden = features.hidden(_shift(center, offset), weights)
        logits += hidden @ matrix
    # argmax on the first maximum -> smallest class index on ties.
    return LabelOutput(
        coord=center,
        label=int(np.argmax(logits)),
        logits=[float(x) for x in logits],
    )


def classify_view(
    view: View, query_coords: list[tuple[int, ...]], weights: ConvWeights
) -> ClassificationResult:
    """Classify the requested voxels for one view without materializing a frame."""
    features = ViewFeatures(view, weights.in_channels, weights.hidden_channels)
    labels: dict[tuple[int, ...], Optional[LabelOutput]] = {}
    empty_coords: list[tuple[int, ...]] = []
    missing_coords: list[tuple[int, ...]] = []
    outputs = 0

    for coord in query_coords:
        _vector, state = features.resolve(coord)
        if state == "nonempty":
            labels[coord] = _forward_output(features, coord, weights)
            outputs += 1
        else:
            labels[coord] = None
            (empty_coords if state == "empty" else missing_coords).append(coord)

    return ClassificationResult(
        view=view,
        weights=weights,
        query_coords=query_coords,
        labels=labels,
        empty_coords=empty_coords,
        missing_coords=missing_coords,
        features=features,
        convolution_outputs=outputs,
    )


def classification_patch(
    from_view: View,
    to_view: View,
    query_coords: list[tuple[int, ...]],
    weights: ConvWeights,
) -> PatchResult:
    """Diff labels between two same-frame views over the query coordinates.

    When the pooled-vector support of an output is identical in both views
    the convolution runs only once and its result is reused (the output is
    reported in ``skipped_coords``).  The patch then lists only labels that
    were added, re-classified or removed.
    """
    if from_view.frame is not to_view.frame:
        raise APIError(
            409,
            "VIEW_FRAME_MISMATCH",
            f"view {from_view.view_id} belongs to frame "
            f"{from_view.frame.frame_id} but view {to_view.view_id} belongs to "
            f"{to_view.frame.frame_id}; patches require two views of one frame",
        )

    from_features = ViewFeatures(
        from_view, weights.in_channels, weights.hidden_channels
    )
    to_features = ViewFeatures(
        to_view, weights.in_channels, weights.hidden_channels
    )
    from_labels: dict[tuple[int, ...], Optional[LabelOutput]] = {}
    to_labels: dict[tuple[int, ...], Optional[LabelOutput]] = {}
    entries: list[PatchEntry] = []
    unchanged: list[tuple[int, ...]] = []
    skipped: list[tuple[int, ...]] = []
    outputs = 0

    for coord in query_coords:
        sig_from = support_signature(from_features, coord, weights)
        sig_to = support_signature(to_features, coord, weights)

        if sig_from == sig_to:
            # Identical non-empty positions and pool vectors -> identical
            # network input -> skip this output's convolutions in both views.
            _vec, state = from_features.resolve(coord)
            if state == "nonempty":
                shared = _forward_output(from_features, coord, weights)
                outputs += 1
                from_labels[coord] = shared
                to_labels[coord] = LabelOutput(coord, shared.label, list(shared.logits))
            else:
                from_labels[coord] = None
                to_labels[coord] = None
            skipped.append(coord)
            unchanged.append(coord)
            continue

        _fv, state_from = from_features.resolve(coord)
        _tv, state_to = to_features.resolve(coord)

        if state_from == "nonempty":
            old = _forward_output(from_features, coord, weights)
            outputs += 1
        else:
            old = None
        if state_to == "nonempty":
            new = _forward_output(to_features, coord, weights)
            outputs += 1
        else:
            new = None
        from_labels[coord] = old
        to_labels[coord] = new

        if old is None and new is not None:
            entries.append(PatchEntry(
                kind="added", coord=coord,
                new_label=new.label, new_logits=list(new.logits),
            ))
        elif old is not None and new is None:
            entries.append(PatchEntry(
                kind="removed", coord=coord, old_label=old.label,
            ))
        elif old is not None and new is not None and old.label != new.label:
            entries.append(PatchEntry(
                kind="changed", coord=coord,
                old_label=old.label, new_label=new.label,
                old_logits=list(old.logits), new_logits=list(new.logits),
            ))
        else:
            unchanged.append(coord)

    # Self-check: applying the patch to the "from" labels must reproduce the
    # labels of a direct classification on the "to" view.
    replayed = dict(from_labels)
    for entry in entries:
        if entry.kind == "removed":
            replayed[entry.coord] = None
        else:
            replayed[entry.coord] = LabelOutput(
                entry.coord,
                entry.new_label if entry.new_label is not None else -1,
                list(entry.new_logits or []),
            )
    replay_matches = all(
        (replayed.get(c) is None and to_labels.get(c) is None)
        or (
            replayed.get(c) is not None
            and to_labels.get(c) is not None
            and replayed[c].label == to_labels[c].label  # type: ignore[union-attr]
        )
        for c in query_coords
    )

    return PatchResult(
        from_view=from_view,
        to_view=to_view,
        weights=weights,
        query_coords=query_coords,
        from_labels=from_labels,
        to_labels=to_labels,
        entries=entries,
        unchanged_coords=unchanged,
        skipped_coords=skipped,
        from_features=from_features,
        to_features=to_features,
        convolution_outputs=outputs,
        replay_matches_direct=replay_matches,
    )
