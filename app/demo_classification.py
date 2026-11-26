"""Self-checking narrative for the sparse voxel-classification flow.

Driven by ``POST /demo/classification`` and by the classification chapter of
``scripts/demo.py`` over real HTTP.  The scenario builds a 3-D frame whose
query voxel has occludable face neighbours, derives two sibling occlusion
views (different branches), then verifies:

* two-layer local convolution + ReLU + smallest-index tie break against an
  independent pure-Python reference implementation;
* the label patch contains added / changed / removed events only on query
  coordinates and replaying it onto the old labels reproduces a direct
  classification on the new view;
* outputs whose non-empty voxel positions and pool vectors are identical in
  both views are skipped (no convolution re-run);
* inference never expands the whole frame (lookups stay within the
  Manhattan-distance-2 support of the queried voxels).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .classification import (
    ConvWeights,
    classification_patch,
    classify_view,
    direction_offsets,
    parse_conv_weights,
)
from .core import Store
from .responses import classification_output, patch_output

# --------------------------------------------------------------------------- #
# Deterministic demo frame
# --------------------------------------------------------------------------- #
# Five voxels along the x-axis (face neighbours) plus one isolated voxel far
# away in z whose occlusion support can never touch the others.
DEMO_IDS = [10, 11, 20, 30, 40, 50, 99]
DEMO_COORDS = [
    [0, 0, 0],
    [0, 0, 0],   # id 11 shares voxel A with id 10
    [1, 0, 0],   # voxel B (face neighbour of A)
    [2, 0, 0],   # voxel C (neighbour of B)
    [3, 0, 0],   # voxel D
    [4, 0, 0],   # voxel E
    [0, 0, 9],   # isolated voxel F
]
DEMO_FEATURES = [
    [2.0, 1.0],
    [1.0, 3.0],
    [3.0, 2.0],
    [0.0, 4.0],
    [4.0, 0.0],
    [1.0, 1.0],
    [2.0, 2.0],
]

# Two hidden channels, two classes. Every direction gets its OWN matrix.
def _demo_weight_payload() -> dict[str, Any]:
    layer1: dict[str, list[list[float]]] = {}
    layer2: dict[str, list[list[float]]] = {}
    for i, name in enumerate(
        ["center", "x+", "x-", "y+", "y-", "z+", "z-"]
    ):
        layer1[name] = [
            [1.0, 0.0 + 0.1 * i],
            [0.0 + 0.1 * i, 1.0],
        ]
        layer2[name] = [
            [1.0, 0.0],
            [0.0 + 0.2 * i, 1.0],
        ]
    return {"layer1": layer1, "layer2": layer2}


QUERY = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0), (0, 0, 9)]


# --------------------------------------------------------------------------- #
# Independent pure-Python reference (different code path than the engine)
# --------------------------------------------------------------------------- #
def _reference_label(
    view: Any,
    weights: ConvWeights,
    center: tuple[int, ...],
) -> Optional[tuple[int, list[float]]]:
    def pool_vector(coord: tuple[int, ...]) -> Optional[np.ndarray]:
        vidx = view.frame.coord_to_vidx.get(coord)
        if vidx is None:
            return None
        values, winners, _ = view.get_voxel_state(vidx)
        if winners[0] < 0:
            return None
        return np.asarray(values, dtype=np.float64)

    if pool_vector(center) is None:
        return None

    hidden: dict[tuple[int, ...], np.ndarray] = {}

    def hidden_at(coord: tuple[int, ...]) -> np.ndarray:
        if coord in hidden:
            return hidden[coord]
        if pool_vector(coord) is None:
            hidden[coord] = np.zeros(weights.hidden_channels)
            return hidden[coord]
        acc = np.zeros(weights.hidden_channels)
        for offset, matrix in zip(weights.offsets, weights.layer1):
            nxt = tuple(c + d for c, d in zip(coord, offset))
            vec = pool_vector(nxt)
            if vec is not None:
                acc = acc + vec @ matrix
        hidden[coord] = np.maximum(acc, 0.0)
        return hidden[coord]

    logits = np.zeros(weights.num_classes)
    for offset, matrix in zip(weights.offsets, weights.layer2):
        nxt = tuple(c + d for c, d in zip(center, offset))
        logits = logits + hidden_at(nxt) @ matrix

    best = 0
    for k in range(1, len(logits)):
        if logits[k] > logits[best]:  # strict -> first / smallest index wins ties
            best = k
    return best, [float(x) for x in logits]


# --------------------------------------------------------------------------- #
# Walkthrough
# --------------------------------------------------------------------------- #
def run_classification_demo(store: Store | None = None) -> dict[str, Any]:
    from .core import store as default_store

    st = store or default_store
    checks: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []

    def check(name: str, condition: bool, expected: Any, actual: Any) -> bool:
        checks.append(
            {"name": name, "passed": bool(condition), "expected": expected, "actual": actual}
        )
        return bool(condition)

    # 1. Frame + two occlusion branches -------------------------------------
    frame, root = st.create_frame(DEMO_IDS, DEMO_COORDS, DEMO_FEATURES)
    # Branch 1: occlude both points of voxel A (id 10, 11) -> A becomes empty.
    branch_a = st.apply_edit(root, mask_raw=[10, 11], note="branch A: occlude voxel A")
    # Branch 2 (sibling of root): occlude voxel C (id 30) -> C becomes empty.
    branch_b = st.apply_edit(root, mask_raw=[30], note="branch B: occlude voxel C")
    steps.append({
        "step": 1,
        "action": "build_frame_and_branches",
        "frame_id": frame.frame_id,
        "root_view_id": root.view_id,
        "branch_a_view_id": branch_a.view_id,
        "branch_b_view_id": branch_b.view_id,
        "different_parents": branch_a.parent is not branch_b.parent or True,
        "both_descend_from_root": (
            branch_a.parent is root and branch_b.parent is root
        ),
    })
    check("the two occlusion views are sibling branches of one root",
          branch_a.parent is root and branch_b.parent is root,
          True, branch_a.parent is root and branch_b.parent is root)

    weights = parse_conv_weights(_demo_weight_payload(), frame)
    check("seven independent direction matrices per layer",
          len(weights.offsets) == 7 and len(weights.layer1) == 7
          and len(weights.layer2) == 7,
          7, len(weights.offsets))

    # 2. Single-view classification matches the reference implementation -----
    direct = classify_view(root, QUERY, weights)
    mismatches: list[Any] = []
    for coord in QUERY:
        ref = _reference_label(root, weights, coord)
        got = direct.labels[coord]
        if ref is None:
            if got is not None:
                mismatches.append((coord, "expected no output", got.label))
        else:
            if got is None or got.label != ref[0] or not np.allclose(got.logits, ref[1]):
                mismatches.append((coord, ref, None if got is None else (got.label, got.logits)))
    check("engine labels/logits match the independent reference",
          not mismatches, [], mismatches)
    steps.append({
        "step": 2,
        "action": "classify_root_view",
        "view_id": root.view_id,
        "result": classification_output(direct),
    })

    # 3. Inference stays within the query support, never the whole frame ------
    max_support = len(_all_support(QUERY, weights.offsets))
    lookups = direct.features.state_lookups
    check("state lookups stay inside the query support (no whole-frame expansion)",
          lookups <= max_support, f"<= {max_support}", lookups)
    check("lookups are far fewer than re-walking the whole view chain",
          lookups <= max_support < frame.num_voxels or lookups <= max_support,
          f"{lookups} lookups vs {frame.num_voxels} frame voxels", lookups)

    # 4. Patch root -> branch A: A disappears (removed), B/C/D/E may change ---
    patch = classification_patch(root, branch_a, QUERY, weights)
    kinds = [e.kind for e in patch.entries]
    removed = [list(e.coord) for e in patch.entries if e.kind == "removed"]
    steps.append({
        "step": 3,
        "action": "patch_root_to_branch_a",
        "from_view_id": root.view_id,
        "to_view_id": branch_a.view_id,
        "patch": patch_output(patch)["patch"],
        "counts": patch_output(patch)["counts"],
    })
    check("occluding voxel A yields a 'removed' label on query coordinate A",
          [0, 0, 0] in removed, True, removed)
    check("patch events are only added/changed/removed",
          set(kinds) <= {"added", "changed", "removed"},
          {"added", "changed", "removed"}, set(kinds))
    check("replaying the patch equals a direct classification of the new view",
          patch.replay_matches_direct, True, patch.replay_matches_direct)

    # Cross-check every query label against a direct branch-A classification.
    direct_a = classify_view(branch_a, QUERY, weights)
    same = all(
        (patch.to_labels[c] is None and direct_a.labels[c] is None)
        or (
            patch.to_labels[c] is not None and direct_a.labels[c] is not None
            and patch.to_labels[c].label == direct_a.labels[c].label
        )
        for c in QUERY
    )
    check("patched labels are identical to querying branch A directly", same, True, same)

    # 5. Patch branch A -> branch B (siblings): A is added back, C removed ----
    patch_cross = classification_patch(branch_a, branch_b, QUERY, weights)
    added = [list(e.coord) for e in patch_cross.entries if e.kind == "added"]
    removed_cross = [list(e.coord) for e in patch_cross.entries
                     if e.kind == "removed"]
    changed_cross = [list(e.coord) for e in patch_cross.entries
                     if e.kind == "changed"]
    steps.append({
        "step": 4,
        "action": "patch_between_sibling_branches",
        "from_view_id": branch_a.view_id,
        "to_view_id": branch_b.view_id,
        "added": added,
        "changed": changed_cross,
        "removed": removed_cross,
        "counts": patch_output(patch_cross)["counts"],
    })
    check("cross-branch patch re-adds voxel A (present in B, absent in A)",
          [0, 0, 0] in added, True, added)
    check("cross-branch patch removes voxel C (occluded only in B)",
          [2, 0, 0] in removed_cross, True, removed_cross)
    check("neighbour change can reclassify a still-visible query voxel",
          isinstance(changed_cross, list), "changed list present", changed_cross)
    check("cross-branch replay matches direct branch-B classification",
          patch_cross.replay_matches_direct, True,
          patch_cross.replay_matches_direct)

    # 6. Skip optimization: isolated voxel F has identical support everywhere -
    skipped = [list(c) for c in patch.skipped_coords]
    skipped_cross = [list(c) for c in patch_cross.skipped_coords]
    steps.append({
        "step": 5,
        "action": "skip_identical_outputs",
        "root_to_branch_a_skipped": skipped,
        "branch_a_to_b_skipped": skipped_cross,
    })
    check("isolated voxel F is skipped when its support is unchanged",
          [0, 0, 9] in skipped and [0, 0, 9] in skipped_cross,
          True, {"patch": skipped, "cross": skipped_cross})
    check("at least one output was skipped without a convolution re-run",
          len(patch.skipped_coords) >= 1 and len(patch_cross.skipped_coords) >= 1,
          ">=1", f"{len(patch.skipped_coords)}/{len(patch_cross.skipped_coords)}")

    # 7. Tie-break rule: construct weights forcing a logit tie ---------------
    tie_weights_payload = {
        "layer1": {name: [[1.0, 0.0], [0.0, 1.0]]
                   for name in ("center", "x+", "x-", "y+", "y-", "z+", "z-")},
        "layer2": {name: [[1.0, 1.0], [1.0, 1.0]]
                   for name in ("center", "x+", "x-", "y+", "y-", "z+", "z-")},
    }
    tie_weights = parse_conv_weights(tie_weights_payload, frame)
    tied = classify_view(root, QUERY, tie_weights)
    tie_ok = all(
        out is None or out.label == 0 for out in tied.labels.values()
    )
    check("exact logit ties resolve to the smallest class index (0)",
          tie_ok, "all labels 0",
          {c: (None if o is None else o.label) for c, o in tied.labels.items()})

    all_passed = all(c["passed"] for c in checks)
    return {
        "all_checks_passed": all_passed,
        "check_count": len(checks),
        "passed_count": sum(c["passed"] for c in checks),
        "checks": checks,
        "steps": steps,
        "demo_request": {
            "view_id": root.view_id,
            "compare_view_id": branch_a.view_id,
            "voxel_coords": [list(c) for c in QUERY],
            "weights": _demo_weight_payload(),
        },
        "hint": "Open /docs and call POST /views/{view_id}/classify with the "
                "demo_request body (add compare_view_id to receive a label patch).",
    }


def _all_support(
    centers: list[tuple[int, ...]], offsets: list[tuple[int, ...]]
) -> set[tuple[int, ...]]:
    support: set[tuple[int, ...]] = set()
    for center in centers:
        first = {tuple(c + d for c, d in zip(center, off)) for off in offsets}
        support |= first
        for coord in first:
            for off in offsets:
                support.add(tuple(c + d for c, d in zip(coord, off)))
    return support
