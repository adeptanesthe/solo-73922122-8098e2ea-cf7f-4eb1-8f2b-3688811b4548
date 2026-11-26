"""Engine tests for the sparse two-layer voxel classifier.

Covers: independent reference equivalence, empty-neighbour zero contribution,
ReLU placement, smallest-index tie break, label-patch events, the skip
optimization, sibling branches and the "never expand the whole frame" rule.
"""

import sys

import numpy as np
import pytest

sys.path.insert(0, "/workspace")

from app.classification import (  # noqa: E402
    classification_patch,
    classify_view,
    direction_offsets,
    direction_key_map,
    parse_conv_weights,
    parse_query_coords,
    support_coords,
    support_signature,
)
from app.core import APIError, Store  # noqa: E402


# Five voxels on the x axis plus an isolated far voxel.
IDS = [10, 11, 20, 30, 40, 50, 99]
COORDS = [
    [0, 0, 0],
    [0, 0, 0],
    [1, 0, 0],
    [2, 0, 0],
    [3, 0, 0],
    [4, 0, 0],
    [0, 0, 9],
]
FEATS = [
    [2.0, 1.0],
    [1.0, 3.0],
    [3.0, 2.0],
    [0.0, 4.0],
    [4.0, 0.0],
    [1.0, 1.0],
    [2.0, 2.0],
]
QUERY = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0), (0, 0, 9)]


def weights_payload(seed: int = 0) -> dict:
    layer1, layer2 = {}, {}
    for i, name in enumerate(
        ["center", "x+", "x-", "y+", "y-", "z+", "z-"]
    ):
        layer1[name] = [[1.0, 0.1 * (i + seed)], [0.1 * (i + seed), 1.0]]
        layer2[name] = [[1.0, 0.0], [0.2 * (i + seed), 1.0]]
    return {"layer1": layer1, "layer2": layer2}


@pytest.fixture()
def world():
    st = Store()
    frame, root = st.create_frame(IDS, COORDS, FEATS)
    branch_a = st.apply_edit(root, mask_raw=[10, 11])  # empties voxel A
    branch_b = st.apply_edit(root, mask_raw=[30])      # empties voxel C
    weights = parse_conv_weights(weights_payload(), frame)
    return st, frame, root, branch_a, branch_b, weights


def reference_label(view, weights, center):
    """Independent brute-force implementation over pool vectors."""
    def vec(coord):
        vidx = view.frame.coord_to_vidx.get(coord)
        if vidx is None:
            return None
        values, winners, _ = view.get_voxel_state(vidx)
        if winners[0] < 0:
            return None
        return np.asarray(values, dtype=np.float64)

    if vec(center) is None:
        return None
    hidden_cache = {}

    def hidden(coord):
        if coord in hidden_cache:
            return hidden_cache[coord]
        if vec(coord) is None:
            hidden_cache[coord] = np.zeros(weights.hidden_channels)
            return hidden_cache[coord]
        acc = np.zeros(weights.hidden_channels)
        for off, mat in zip(weights.offsets, weights.layer1):
            n = tuple(a + b for a, b in zip(coord, off))
            v = vec(n)
            if v is not None:
                acc += v @ mat
        hidden_cache[coord] = np.maximum(acc, 0.0)
        return hidden_cache[coord]

    logits = np.zeros(weights.num_classes)
    for off, mat in zip(weights.offsets, weights.layer2):
        n = tuple(a + b for a, b in zip(center, off))
        logits += hidden(n) @ mat
    return int(np.argmax(logits)), [float(x) for x in logits]


def test_direction_bookkeeping():
    offsets = direction_offsets(3)
    assert offsets[0] == (0, 0, 0)
    assert len(offsets) == 7
    keys = direction_key_map(3)
    assert keys["center"] == (0, 0, 0)
    assert keys["x+"] == (1, 0, 0)
    assert keys["x-"] == (-1, 0, 0)
    assert keys["zp"] == (0, 0, 1)  # compact alias
    assert keys["axis2_minus"] == (0, 0, -1)
    # Support set of one output is the Manhattan-distance-<=2 ball.
    support = support_coords((1, 1, 1), offsets)
    assert (1, 1, 1) in support
    assert (3, 1, 1) in support      # two x steps, distance 2
    assert (1, 4, 1) not in support  # Manhattan distance 3, beyond two layers
    assert len(support) == 25        # 1 + 6 + 18 Manhattan-ball positions
    assert len(support) == 25


def test_engine_matches_brute_force_reference(world):
    _, _, root, _, _, weights = world
    result = classify_view(root, QUERY, weights)
    for coord in QUERY:
        ref = reference_label(root, weights, coord)
        got = result.labels[coord]
        assert ref is not None and got is not None
        assert got.label == ref[0]
        assert np.allclose(got.logits, ref[1])


def test_relu_is_applied_after_first_layer_only(world):
    _, frame, root, _, _, _ = world
    # Negative-only hidden activations would survive without ReLU and change
    # the second-layer result; pick weights making some accumulators negative.
    payload = {
        "layer1": {"center": [[-2.0, 0.0], [0.0, -3.0]]},
        "layer2": {"center": [[1.0, 0.0], [0.0, 1.0]]},
    }
    weights = parse_conv_weights(payload, frame)
    result = classify_view(root, [(0, 0, 0)], weights)
    ref = reference_label(root, weights, (0, 0, 0))
    # Reference applies np.maximum(..., 0) at layer 1 too.
    assert result.labels[(0, 0, 0)].label == ref[0]
    # And the hidden vector at the center must be exactly zero (all negative).
    hidden = result.features.hidden((0, 0, 0), weights)
    assert np.all(hidden == 0.0)


def test_tie_breaks_to_smallest_class_index(world):
    _, frame, root, _, _, _ = world
    payload = {
        "layer1": {name: [[1.0, 0.0], [0.0, 1.0]]
                   for name in ("center", "x+", "x-", "y+", "y-", "z+", "z-")},
        "layer2": {name: [[1.0, 1.0], [1.0, 1.0]]
                   for name in ("center", "x+", "x-", "y+", "y-", "z+", "z-")},
    }
    weights = parse_conv_weights(payload, frame)
    result = classify_view(root, QUERY, weights)
    for coord in QUERY:
        out = result.labels[coord]
        assert out is not None and out.label == 0
        assert all(abs(a - b) < 1e-12 for a, b in zip(out.logits, out.logits[1:]))


def test_empty_and_missing_neighbours_contribute_zero(world):
    _, _, root, branch_a, _, weights = world
    # In branch A voxel (0,0,0) is empty -> it must produce no output, and its
    # neighbour (1,0,0) must classify as if the missing neighbour were the
    # zero vector (not padded with any stored value).
    result = classify_view(branch_a, QUERY, weights)
    assert result.labels[(0, 0, 0)] is None
    assert (0, 0, 0) in result.empty_coords
    ref_b = reference_label(branch_a, weights, (1, 0, 0))
    assert result.labels[(1, 0, 0)].label == ref_b[0]

    # A coordinate that is not a frame voxel at all -> missing, no output.
    missing = classify_view(root, [(7, 7, 7)], weights)
    assert missing.labels[(7, 7, 7)] is None
    assert missing.missing_coords == [(7, 7, 7)]
    assert missing.empty_coords == []


def test_neighbours_outside_query_still_participate(world):
    _, _, root, _, _, weights = world
    # Query only voxel B, but its convolution must see A and C (not queried).
    only_b = classify_view(root, [(1, 0, 0)], weights)
    full = classify_view(root, QUERY, weights)
    assert only_b.labels[(1, 0, 0)].label == full.labels[(1, 0, 0)].label
    assert np.allclose(
        only_b.labels[(1, 0, 0)].logits, full.labels[(1, 0, 0)].logits
    )
    # Masking an outside-query neighbour C changes B's prediction.
    _, _, _, _, branch_b, _ = world
    b_in_branch = classify_view(branch_b, [(1, 0, 0)], weights)
    # B itself stays non-empty but its support changed.
    assert b_in_branch.labels[(1, 0, 0)] is not None
    changed = [
        a != b for a, b in zip(
            b_in_branch.labels[(1, 0, 0)].logits,
            only_b.labels[(1, 0, 0)].logits,
        )
    ]
    assert any(changed)


def test_patch_events_added_changed_removed(world):
    _, _, root, branch_a, branch_b, weights = world
    patch = classification_patch(root, branch_a, QUERY, weights)
    by_coord = {e.coord: e for e in patch.entries}
    assert by_coord[(0, 0, 0)].kind == "removed"
    assert all(e.kind in {"added", "changed", "removed"} for e in patch.entries)
    assert patch.replay_matches_direct is True

    # Sibling branches: A is empty in branch A but present in branch B -> added.
    cross = classification_patch(branch_a, branch_b, QUERY, weights)
    cross_kinds = {e.coord: e.kind for e in cross.entries}
    assert cross_kinds[(0, 0, 0)] == "added"
    assert cross_kinds[(2, 0, 0)] == "removed"
    assert cross.replay_matches_direct is True


def test_patch_equals_direct_classification(world):
    _, _, root, branch_a, branch_b, weights = world
    for base, target in ((root, branch_a), (branch_a, branch_b),
                         (branch_b, root)):
        patch = classification_patch(base, target, QUERY, weights)
        direct = classify_view(target, QUERY, weights)
        for coord in QUERY:
            want = direct.labels[coord]
            got = patch.to_labels[coord]
            if want is None:
                assert got is None
            else:
                assert got is not None and got.label == want.label
                assert np.allclose(got.logits, want.logits)
        assert patch.replay_matches_direct is True


def test_skip_when_support_positions_and_vectors_identical(world, monkeypatch):
    _, _, root, branch_a, _, weights = world
    # The isolated voxel F's Manhattan-<=2 ball contains no other frame voxel,
    # so its signature is identical across views -> its convolution is skipped.
    sig_root = support_signature(
        classify_view(root, QUERY, weights).features, (0, 0, 9), weights
    )
    sig_a = support_signature(
        classify_view(branch_a, QUERY, weights).features, (0, 0, 9), weights
    )
    assert sig_root == sig_a

    patch = classification_patch(root, branch_a, QUERY, weights)
    assert (0, 0, 9) in patch.skipped_coords
    # Skipped output labels are still present and identical in both views.
    assert patch.from_labels[(0, 0, 9)].label == patch.to_labels[(0, 0, 9)].label

    # A changed voxel must NOT be skipped.
    assert (0, 0, 0) not in patch.skipped_coords


def test_identical_view_skips_everything(world):
    _, _, root, _, _, weights = world
    patch = classification_patch(root, root, QUERY, weights)
    assert len(patch.skipped_coords) == len(QUERY)
    assert patch.entries == []
    # One convolution per output only (not twice).
    assert patch.convolution_outputs == len(QUERY)
    assert patch.replay_matches_direct is True


def test_inference_never_expands_whole_frame(world, monkeypatch):
    _, frame, root, branch_a, _, weights = world
    result = classify_view(root, QUERY, weights)
    support = set()
    for c in QUERY:
        support |= set(support_coords(c, weights.offsets))
    # Only support coordinates can trigger delta-chain lookups.
    assert result.features.state_lookups <= len(support)
    # The support is a coordinate-space neighbourhood ball, larger than the
    # frame's actual voxel count even though only real voxels get looked up.
    assert len(support) > frame.num_voxels

    # Spy: the whole-frame resolver must never be invoked during inference.
    calls = []
    monkeypatch.setattr(
        type(root), "resolved_voxel_states",
        lambda self: calls.append(1) or {},
    )
    classify_view(branch_a, QUERY, weights)
    classification_patch(root, branch_a, QUERY, weights)
    assert calls == []


def test_cross_frame_patch_rejected(world):
    st, frame, root, branch_a, _, weights = world
    other_frame, other_root = st.create_frame([1], [[0, 0, 0]], [[1.0, 1.0]])
    with pytest.raises(APIError) as ei:
        classification_patch(root, other_root, QUERY, weights)
    assert ei.value.code == "VIEW_FRAME_MISMATCH"


def test_weight_validation(world):
    st, frame, root, branch_a, branch_b, _ = world
    with pytest.raises(APIError) as ei:
        parse_conv_weights({"layer1": {"center": [[1.0]]},
                            "layer2": {"center": [[1.0]]}}, frame)
    assert ei.value.code == "WEIGHT_SHAPE_MISMATCH"  # 1 input channel != 2

    with pytest.raises(APIError) as ei:
        parse_conv_weights(
            {"layer1": {"bogus": [[1.0, 0.0], [0.0, 1.0]]},
             "layer2": {"center": [[1.0], [1.0]]}}, frame)
    assert ei.value.code == "DIRECTION_KEY_UNKNOWN"

    with pytest.raises(APIError) as ei:
        parse_conv_weights({"layer1": {"center": [[1.0, 0.0]]}}, frame)
    assert ei.value.code == "MISSING_LAYER_WEIGHTS"

    # Shared matrix + zero-filled missing directions are accepted and produce
    # the same result as spelling out all seven directions explicitly.
    shared = parse_conv_weights(
        {"layer1": [[1.0, 0.5], [0.5, 1.0]],
         "layer2": [[1.0, 0.0], [0.0, 1.0]]}, frame)
    explicit = parse_conv_weights(
        {"layer1": {n: [[1.0, 0.5], [0.5, 1.0]]
                    for n in ("center", "x+", "x-", "y+", "y-", "z+", "z-")},
         "layer2": {n: [[1.0, 0.0], [0.0, 1.0]]
                    for n in ("center", "x+", "x-", "y+", "y-", "z+", "z-")}},
        frame)
    r1 = classify_view(root, [(0, 0, 0)], shared)
    r2 = classify_view(root, [(0, 0, 0)], explicit)
    assert np.allclose(r1.labels[(0, 0, 0)].logits,
                       r2.labels[(0, 0, 0)].logits)


def test_query_parsing_dedup_and_dimensions(world):
    _, frame, *_ = world
    payload = {
        "voxel_coords": [[0, 0, 0], [0, 0, 0], {"coord": [1, 0, 0]}, "2,0,0"],
        "weights": weights_payload(),
    }
    coords = parse_query_coords(payload, frame)
    assert coords == [(0, 0, 0), (1, 0, 0), (2, 0, 0)]

    with pytest.raises(APIError) as ei:
        parse_query_coords({"voxel_coords": [[0, 0]]}, frame)
    assert ei.value.code == "QUERY_COORD_DIM_MISMATCH"

    with pytest.raises(APIError) as ei:
        parse_query_coords({"voxel_coords": []}, frame)
    assert ei.value.code == "QUERY_REQUIRED"
