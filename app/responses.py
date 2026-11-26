"""JSON response builders for frames, views and forward outputs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .classification import support_coords
from .core import Frame, View

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .classification import ClassificationResult, PatchResult


def frame_summary(frame: Frame, initial_view_id: int | None = None) -> dict[str, Any]:
    root_id = initial_view_id
    if root_id is None:
        root_id = _root_view_id(frame)
    return {
        "frame_id": frame.frame_id,
        "id": frame.frame_id,
        "point_count": frame.num_points,
        "num_points": frame.num_points,
        "voxel_count": frame.num_voxels,
        "num_voxels": frame.num_voxels,
        "channels": frame.channels,
        "feature_channels": frame.channels,
        "coord_dim": frame.coord_dim,
        "initial_view_id": root_id,
        "initial_view": str(root_id),
        "created_at": frame.created_at,
    }


def _root_view_id(frame: Frame) -> int | None:
    # Late import to avoid a cycle; the store attaches views.
    from .core import store

    for view in store.views.values():
        if view.frame is frame and view.parent is None:
            return view.view_id
    return None


def view_meta(view: View) -> dict[str, Any]:
    return {
        "view_id": view.view_id,
        "id": view.view_id,
        "view_no": view.view_id,
        "view_ref_aliases": [str(view.view_id), f"v{view.view_id}", f"view-{view.view_id}"],
        "frame_id": view.frame.frame_id,
        "parent_view_id": view.parent.view_id if view.parent else None,
        "base_view_id": view.parent.view_id if view.parent else None,
        "depth": view.depth,
        "is_initial": view.parent is None,
        "note": view.note,
        "created_at": view.created_at,
        "changed_points": view.changed_points,
        "changed_point_count": view.changed_points,
        "changed_point_ids": [view.frame.point_ids[p] for p in view.changed_pidx],
        "recomputed_voxels": view.recomputed_voxels,
        "recomputed_voxel_count": view.recomputed_voxels,
        "recomputed_channels": view.recomputed_channels,
        "dirty_voxel_indices": [int(v) for v in view.dirty_vidx],
        "delta": view.delta_stats(),
        "resident_delta": view.delta_stats(),
    }


def view_output(view: View) -> dict[str, Any]:
    """Full forward output of a view (all currently non-empty voxels)."""
    frame = view.frame
    states = view.resolved_voxel_states()

    voxels: list[dict[str, Any]] = []
    voxel_coords: list[list[int]] = []
    max_values_col: list[list[float]] = []
    winner_col: list[list[Any]] = []
    source_col: list[int] = []
    empty_coords: list[list[int]] = []
    empty_indices: list[int] = []

    for vidx in sorted(states.keys()):
        values, winners_pidx, source_view = states[vidx]
        coord = frame.voxel_coord(vidx)
        if winners_pidx[0] < 0:
            empty_indices.append(vidx)
            empty_coords.append(coord)
            continue
        vals = [float(x) for x in values]
        winner_ids = [
            frame.point_ids[int(p)] if p >= 0 else None for p in winners_pidx
        ]
        entry = {
            "voxel_index": vidx,
            "voxel_id": vidx,
            "voxel_coord": coord,
            "coord": coord,
            "coordinates": coord,
            "is_empty": False,
            "nonempty": True,
            "max_values": vals,
            "values": vals,
            "channel_max": vals,
            "winner_point_ids": winner_ids,
            "argmax_point_ids": winner_ids,
            "winners": winner_ids,
            "source_view_id": source_view,
        }
        voxels.append(entry)
        voxel_coords.append(coord)
        max_values_col.append(vals)
        winner_col.append(winner_ids)
        source_col.append(source_view)

    meta = view_meta(view)
    meta.update(
        {
            "channels": frame.channels,
            "feature_channels": frame.channels,
            "nonempty_voxel_count": len(voxels),
            "non_empty_voxels": len(voxels),
            "voxel_count": frame.num_voxels,
            "voxels": voxels,
            # Columnar aliases, handy for vectorized training loops.
            "voxel_coords": voxel_coords,
            "coords": voxel_coords,
            "max_values": max_values_col,
            "values": max_values_col,
            "pooled_values": max_values_col,
            "winner_point_ids": winner_col,
            "argmax_point_ids": winner_col,
            "winner_source_view_ids": source_col,
            "empty_voxel_indices": empty_indices,
            "empty_voxel_coords": empty_coords,
        }
    )
    return meta


def frame_detail(frame: Frame) -> dict[str, Any]:
    summary = frame_summary(frame)
    voxels = []
    for vidx in range(frame.num_voxels):
        members = frame.members(vidx)
        voxels.append(
            {
                "voxel_index": vidx,
                "voxel_coord": frame.voxel_coord(vidx),
                "point_ids": [frame.point_ids[int(p)] for p in members],
                "point_count": int(len(members)),
            }
        )
    summary.update(
        {
            "point_ids": list(frame.point_ids),
            "voxels": voxels,
        }
    )
    return summary


# --------------------------------------------------------------------------- #
# Voxel classification responses
# --------------------------------------------------------------------------- #
def _coord(coord: tuple[int, ...]) -> list[int]:
    return [int(x) for x in coord]


def classification_output(result: "ClassificationResult") -> dict[str, Any]:
    """Full response for single-view voxel classification."""
    labels: list[dict[str, Any]] = []
    for coord in result.query_coords:
        output = result.labels[coord]
        if output is None:
            continue
        labels.append(
            {
                "voxel_coord": _coord(coord),
                "coord": _coord(coord),
                "label": output.label,
                "class_index": output.label,
                "logits": output.logits,
                "scores": output.logits,
            }
        )

    label_by_coord = {
        ",".join(str(x) for x in coord): (
            None if output is None
            else {"label": output.label, "logits": output.logits}
        )
        for coord, output in result.labels.items()
    }

    stats = result.stats()
    return {
        "view_id": result.view.view_id,
        "id": result.view.view_id,
        "frame_id": result.view.frame.frame_id,
        "num_classes": result.weights.num_classes,
        "weights": result.weights.summary(),
        "query_voxel_coords": [_coord(c) for c in result.query_coords],
        "labels": labels,
        "label_count": len(labels),
        "labels_by_voxel": label_by_coord,
        # Voxels that carry no prediction (not a label change -- no output exists).
        "empty_query_voxel_coords": [_coord(c) for c in result.empty_coords],
        "missing_query_voxel_coords": [_coord(c) for c in result.missing_coords],
        "inference_stats": stats,
        "note": (
            "labels are argmax scores of two local sparse convolutions over the "
            "view's max-pool vectors; empty/missing query voxels have no output"
        ),
    }


def patch_output(result: "PatchResult") -> dict[str, Any]:
    """Response for an in-place label patch between two views of one frame."""
    entries = [
        {
            "change": entry.kind,
            "kind": entry.kind,
            "voxel_coord": _coord(entry.coord),
            "coord": _coord(entry.coord),
            "old_label": entry.old_label,
            "new_label": entry.new_label,
            "old_logits": entry.old_logits,
            "new_logits": entry.new_logits,
        }
        for entry in result.entries
    ]

    # The complete "to" view label table on the query coordinates: applying the
    # patch to previously loaded labels must reproduce this exactly.
    labels: list[dict[str, Any]] = []
    for coord in result.query_coords:
        output = result.to_labels[coord]
        if output is None:
            continue
        labels.append(
            {
                "voxel_coord": _coord(coord),
                "coord": _coord(coord),
                "label": output.label,
                "class_index": output.label,
                "logits": output.logits,
                "scores": output.logits,
            }
        )

    return {
        "frame_id": result.from_view.frame.frame_id,
        "from_view_id": result.from_view.view_id,
        "to_view_id": result.to_view.view_id,
        "view_id": result.to_view.view_id,
        "num_classes": result.weights.num_classes,
        "weights": result.weights.summary(),
        "query_voxel_coords": [_coord(c) for c in result.query_coords],
        "patch": entries,
        "changes": entries,
        "change_count": len(entries),
        "counts": {
            "added": sum(1 for e in result.entries if e.kind == "added"),
            "changed": sum(1 for e in result.entries if e.kind == "changed"),
            "removed": sum(1 for e in result.entries if e.kind == "removed"),
            "unchanged": len(result.unchanged_coords),
            "skipped": len(result.skipped_coords),
        },
        "unchanged_voxel_coords": [_coord(c) for c in result.unchanged_coords],
        "skipped_voxel_coords": [_coord(c) for c in result.skipped_coords],
        # Full replacement table on the query coordinates for the new view.
        "labels": labels,
        "label_count": len(labels),
        "replay_matches_direct": result.replay_matches_direct,
        "inference_stats": {
            "query_count": len(result.query_coords),
            "convolution_outputs_computed": result.convolution_outputs,
            "skipped_outputs": len(result.skipped_coords),
            "from_view_state_lookups": result.from_features.state_lookups,
            "to_view_state_lookups": result.to_features.state_lookups,
            "from_layer1_hidden_evaluations": result.from_features.hidden_evaluations,
            "to_layer1_hidden_evaluations": result.to_features.hidden_evaluations,
            "support_positions_per_output": (
                len(support_coords(result.query_coords[0], result.weights.offsets))
                if result.query_coords else 0
            ),
        },
        "note": (
            "apply 'patch' (added/changed/removed) to the labels loaded for "
            "from_view_id; replay_matches_direct confirms the result equals a "
            "direct classification on to_view_id"
        ),
    }
