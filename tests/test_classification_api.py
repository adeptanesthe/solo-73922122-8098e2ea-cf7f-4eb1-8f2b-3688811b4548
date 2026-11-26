"""End-to-end HTTP tests for the voxel classification API."""

import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, "/workspace")

from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


UPLOAD = {
    "point_ids": [10, 11, 20, 30, 40, 50, 99],
    "voxel_coords": [
        [0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0],
        [3, 0, 0], [4, 0, 0], [0, 0, 9],
    ],
    "features": [
        [2.0, 1.0], [1.0, 3.0], [3.0, 2.0], [0.0, 4.0],
        [4.0, 0.0], [1.0, 1.0], [2.0, 2.0],
    ],
}


def weights():
    layer1, layer2 = {}, {}
    for i, name in enumerate(
        ["center", "x+", "x-", "y+", "y-", "z+", "z-"]
    ):
        layer1[name] = [[1.0, 0.1 * i], [0.1 * i, 1.0]]
        layer2[name] = [[1.0, 0.0], [0.2 * i, 1.0]]
    return {"layer1": layer1, "layer2": layer2}


QUERIES = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [0, 0, 9]]


@pytest.fixture()
def scene(client):
    up = client.post("/pointclouds", json=UPLOAD).json()
    root = up["view_id"]
    branch_a = client.post(
        f"/views/{root}/mask", json={"point_ids": [10, 11]}
    ).json()["view_id"]
    branch_b = client.post(
        f"/views/{root}/mask", json={"point_ids": [30]}
    ).json()["view_id"]
    return up["frame_id"], root, branch_a, branch_b


def test_docs_include_classification(client):
    spec = client.get("/openapi.json").json()
    paths = spec["paths"]
    assert "/views/{view_id}/classify" in paths
    assert "/classify" in paths
    assert "/demo/classification" in paths


def test_single_view_classification(client, scene):
    _fid, root, _a, _b = scene
    r = client.post(f"/views/{root}/classify", json={
        "voxel_coords": QUERIES, "weights": weights(),
    })
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["view_id"] == root
    assert j["num_classes"] == 2
    # All six queried frame voxels are non-empty in the root view.
    assert j["label_count"] == 6
    assert j["empty_query_voxel_coords"] == []
    assert j["missing_query_voxel_coords"] == []
    assert len(j["labels"]) == 6
    assert {tuple(v["voxel_coord"]) for v in j["labels"]} == {
        tuple(c) for c in QUERIES
    }
    # Stats prove lazy, query-scoped inference.
    assert j["inference_stats"]["voxel_state_lookups"] <= 6 * 25
    assert j["inference_stats"]["support_positions_per_output"] == 25


def test_empty_and_missing_query_voxels(client, scene):
    _fid, root, branch_a, _b = scene
    r = client.post(f"/views/{branch_a}/classify", json={
        "voxel_coords": [[0, 0, 0], [7, 7, 7]], "weights": weights(),
    })
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["empty_query_voxel_coords"] == [[0, 0, 0]]
    assert j["missing_query_voxel_coords"] == [[7, 7, 7]]
    assert j["label_count"] == 0


def test_label_patch_events_and_consistency(client, scene):
    _fid, root, branch_a, branch_b = scene
    r = client.post(f"/views/{root}/classify", json={
        "voxel_coords": QUERIES,
        "compare_view_id": branch_a,
        "weights": weights(),
    })
    assert r.status_code == 200, r.text
    patch = r.json()
    assert patch["from_view_id"] == root
    assert patch["to_view_id"] == branch_a
    assert patch["replay_matches_direct"] is True

    kinds = {tuple(e["voxel_coord"]): e["kind"] for e in patch["patch"]}
    assert kinds[(0, 0, 0)] == "removed"
    assert patch["counts"]["removed"] >= 1
    # Isolated voxel unchanged and skipped.
    assert [0, 0, 9] in patch["skipped_voxel_coords"]
    assert patch["counts"]["skipped"] >= 1

    # The full replacement table on the new view must match a direct query.
    direct = client.post(f"/views/{branch_a}/classify", json={
        "voxel_coords": QUERIES, "weights": weights(),
    }).json()
    direct_labels = {tuple(v["voxel_coord"]): v["label"] for v in direct["labels"]}
    patch_labels = {tuple(v["voxel_coord"]): v["label"] for v in patch["labels"]}
    assert patch_labels == direct_labels

    # Replay the patch onto the old labels in client code.
    old = client.post(f"/views/{root}/classify", json={
        "voxel_coords": QUERIES, "weights": weights(),
    }).json()
    replayed = {tuple(v["voxel_coord"]): v["label"] for v in old["labels"]}
    for e in patch["patch"]:
        key = tuple(e["voxel_coord"])
        if e["kind"] == "removed":
            replayed.pop(key, None)
        else:
            replayed[key] = e["new_label"]
    assert replayed == direct_labels


def test_patch_between_sibling_branches(client, scene):
    _fid, _root, branch_a, branch_b = scene
    r = client.post(f"/views/{branch_a}/classify", json={
        "voxel_coords": QUERIES,
        "compare_view_id": branch_b,
        "weights": weights(),
    })
    assert r.status_code == 200, r.text
    j = r.json()
    kinds = {tuple(e["voxel_coord"]): e["kind"] for e in j["patch"]}
    assert kinds[(0, 0, 0)] == "added"     # present only in B
    assert kinds[(2, 0, 0)] == "removed"   # occluded only in B
    assert j["replay_matches_direct"] is True


def test_body_level_and_alias_routes(client, scene):
    fid, root, _a, _b = scene
    r = client.post("/classify", json={
        "view_id": root, "voxel_coords": QUERIES, "weights": weights(),
    })
    assert r.status_code == 200, r.text
    assert r.json()["view_id"] == root

    # Frame-scoped route with the "initial" alias.
    r2 = client.post(f"/pointclouds/{fid}/views/initial/classify", json={
        "voxel_coords": QUERIES, "weights": weights(),
    })
    assert r2.status_code == 200, r2.text
    assert r2.json()["view_id"] == root

    # /api/v1 prefix duplicate.
    r3 = client.post("/api/v1/classify", json={
        "view_id": root, "voxel_coords": QUERIES, "weights": weights(),
    })
    assert r3.status_code == 200, r3.text


def test_cross_frame_patch_rejected(client, scene):
    _fid, root, _a, _b = scene
    other = client.post("/pointclouds", json={
        "point_ids": [1],
        "voxel_coords": [[0, 0, 0]],
        "features": [[1.0, 1.0]],
    }).json()
    r = client.post(f"/views/{root}/classify", json={
        "voxel_coords": QUERIES,
        "compare_view_id": other["view_id"],
        "weights": weights(),
    })
    assert r.status_code == 409
    assert r.json()["code"] == "VIEW_FRAME_MISMATCH"


def test_weight_and_query_validation(client, scene):
    _fid, root, _a, _b = scene
    # Wrong input channel count (frame has 2 channels; matrix takes 3).
    r = client.post(f"/views/{root}/classify", json={
        "voxel_coords": QUERIES,
        "weights": {
            "layer1": {"center": [[1.0, 0.0, 0.0],
                                  [0.0, 1.0, 0.0],
                                  [0.0, 0.0, 1.0]]},
            "layer2": {"center": [[1.0], [0.0], [0.0]]},
        },
    })
    assert r.status_code == 422
    assert r.json()["code"] == "WEIGHT_SHAPE_MISMATCH"

    # Unknown direction key.
    r = client.post(f"/views/{root}/classify", json={
        "voxel_coords": QUERIES,
        "weights": {
            "layer1": {"diagonal": [[1.0, 0.0], [0.0, 1.0]]},
            "layer2": {"center": [[1.0], [1.0]]},
        },
    })
    assert r.status_code == 422
    assert r.json()["code"] == "DIRECTION_KEY_UNKNOWN"

    # Missing query.
    r = client.post(f"/views/{root}/classify", json={"weights": weights()})
    assert r.status_code == 422
    assert r.json()["code"] == "QUERY_REQUIRED"

    # Wrong coordinate dimension.
    r = client.post(f"/views/{root}/classify", json={
        "voxel_coords": [[0, 0]], "weights": weights(),
    })
    assert r.status_code == 422
    assert r.json()["code"] == "QUERY_COORD_DIM_MISMATCH"


def test_unknown_view_and_body_view_mismatch(client, scene):
    _fid, root, branch_a, _b = scene
    r = client.post("/views/999999/classify", json={
        "voxel_coords": QUERIES, "weights": weights(),
    })
    assert r.status_code == 404

    r = client.post(f"/views/{root}/classify", json={
        "view_id": branch_a,  # disagrees with path
        "voxel_coords": QUERIES, "weights": weights(),
    })
    assert r.status_code == 409
    assert r.json()["code"] == "VIEW_MISMATCH"


def test_tie_break_smallest_index(client, scene):
    _fid, root, _a, _b = scene
    tie_w = {
        "layer1": {n: [[1.0, 0.0], [0.0, 1.0]]
                   for n in ("center", "x+", "x-", "y+", "y-", "z+", "z-")},
        "layer2": {n: [[1.0, 1.0], [1.0, 1.0]]
                   for n in ("center", "x+", "x-", "y+", "y-", "z+", "z-")},
    }
    j = client.post(f"/views/{root}/classify", json={
        "voxel_coords": QUERIES, "weights": tie_w,
    }).json()
    assert all(v["label"] == 0 for v in j["labels"])


def test_demo_classification_endpoint(client):
    r = client.post("/demo/classification")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["all_checks_passed"] is True, [
        c for c in j["checks"] if not c["passed"]
    ]
    assert j["passed_count"] == j["check_count"]
    # The demo returns a ready-to-reuse request body for /docs.
    assert "demo_request" in j
