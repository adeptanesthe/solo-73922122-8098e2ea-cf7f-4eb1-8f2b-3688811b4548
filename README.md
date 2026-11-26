# Voxel MaxPool Occlusion-View API

FastAPI + NumPy service for the occlusion-view workflow in point-cloud
segmentation training. One uploaded frame derives many immutable **views**
(masking / restoring batches of points). Each edit returns a new view id and
the per-channel maxima of every non-empty voxel. Backward on *any* view routes
upstream voxel gradients to the point ids that were winning **at that view's
time**, with deterministic smallest-id tie-breaking.

## Implemented behavior (requirement map)

| Requirement | Implementation |
| --- | --- |
| Unique point ids, integer voxel coords, equal-length features | `POST /pointclouds`; strict validation (`DUPLICATE_POINT_ID`, `NON_INTEGER_COORD`, `FEATURE_DIM_MISMATCH`, …). Columnar and row-object JSON shapes accepted. |
| Initial view: all points visible | Root view `view_id` returned on upload; empty `vis_delta` means default-visible. |
| Batch mask / restore on **any** view → new view id + all non-empty voxel maxima | `POST /views/{view_id}/mask`, `/restore`, `/edit` (also frame-scoped `…/pointclouds/{fid}/views/{ref}/…`, body-level `/mask`, `/restore`, `/edit`). Response includes `view_id` and full `voxels` / `max_values` / `winner_point_ids`. |
| Ties → smallest point id per channel | Members of each voxel are stored ascending by point id; first-`argmax` therefore selects the smallest id on exact ties. Verified by randomized brute-force tests. |
| Recompute only voxels of actually-changed points | Actual flips are computed against the base view; `dirty_vidx = unique(voxel(p) for p in changed)`. Already-hidden masks / already-visible restores are no-ops and recompute nothing. |
| New-view resident state grows only with changed points + those voxels' channels | A view stores only `vis_delta` (`K`), `changed_pidx` (`K`), and `values`/`winner_pidx` arrays of shape `(D, C)` plus a `(D,)` index. It does **not** retain request id lists. Exposed as `delta` / `resident_delta` in every view response. |
| Backward by view id + upstream gradients of non-empty voxels → sparse point gradients by then-winners | `POST /views/{view_id}/backward` and `POST /backward`. Winners are resolved from that immutable view's delta chain, so old views keep their old routing. Returns `sparse_gradients`, COO `sparse`, `point_gradients`, `gradients_by_point`, and a point-aligned `dense_gradients` for small clouds (auto-sparse at >65 536 cells; `?dense=true` to force). |
| Unknown point id in an edit → reject whole request | All ids are resolved first; any unknown id yields `400 UNKNOWN_POINT_IDS` with the full list, no view allocated/registered, no state change. |
| **Voxel classification on the existing max-pool vectors** | `POST /views/{view_id}/classify` (plus body-level `/classify` and frame-scoped `…/classify`). Input is a view id, the queried 3-D voxel coordinates and two conv weight layers. Each layer sums the center plus six face neighbours over **non-empty voxels only**, with an **independent matrix per direction**; empty/out-of-frame neighbours contribute zero. Layer 1 → ReLU; layer 2 → `argmax` with smallest class index on ties. |
| **In-place label patch when switching occlusion views** | Add `compare_view_id` (any second view of the same frame, including a sibling branch). The response lists, on the query coordinates only, labels that were `added`, `changed` or `removed`, plus the full replacement table; `replay_matches_direct` verifies that applying the patch reproduces a direct classification of the new view. |
| **Query-scoped inference, never a whole-frame expansion** | Only coordinates inside each output's two-layer support (Manhattan distance ≤ 2, 25 positions in 3-D) are resolved through the view's delta chain; neighbours outside the query list still participate. The whole-frame `resolved_voxel_states()` walk is never called. `inference_stats` reports lookups/evaluations. |
| **Skip unchanged outputs** | When two views use the same non-empty voxel positions and the same pool vectors across an output's full support, that output's convolutions are computed once and reused (`skipped_voxel_coords`, `counts.skipped`). |
| Start with Docker Compose; demonstrate mask / restore / old-view backward and occlusion-neighbour label updates from `/docs` | `docker compose up --build` → <http://localhost:8000/docs>. Every endpoint ships prefilled examples; `POST /demo/walkthrough` and `POST /demo/classification` run and self-check the whole story in one call; `scripts/demo.py` drives it over HTTP. |

### Delta-chain design

```
Frame (immutable): ids, int coords, [N,C] features, voxel grouping,
                   per-voxel member indices sorted by point id
View root  (depth 0): results for ALL voxels (baseline resident state)
View child (depth k): parent pointer
                      vis_delta   {pidx: visible}   # K actual flips
                      dirty_vidx  [D]
                      values       [D,C] float64     # recomputed maxima
                      winner_pidx  [D,C] int64 (-1 = empty voxel)
```

Visibility and voxel winners are resolved nearest-ancestor-wins while walking
the parent chain. Children never mutate parents, which is why backward on an
old view stays correct after arbitrary branching.

## Quick start

### Docker Compose

```bash
docker compose up --build
# then open:
#   http://localhost:8000/docs      (Swagger UI)
#   http://localhost:8000/health
```

Host port `8000` can be overridden with `APP_PORT=8080 docker compose up`.

Optional host-side HTTP demo (Python stdlib only):

```bash
python scripts/demo.py http://localhost:8000
# or inside the container:
docker compose exec voxel-pool-api python scripts/demo.py
```

### Local virtualenv (without Docker)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
pytest -q
```

## Demonstrating in `/docs` (click-by-click)

All request bodies already contain working examples — choose an example in
each endpoint and press **Execute**.

1. **One-call self-check:** open `POST /demo/walkthrough` → **Execute**.
   It uploads the demo cloud, masks, restores, branches, performs backward on
   the old masked view, and checks atomic unknown-id rejection
   (`"all_checks_passed": true`).
2. **Upload:** `POST /pointclouds` → Execute. Note `frame_id` and
   `view_id` (the initial all-visible view, e.g. `1`). Voxel 0 winners are
   `[1, 2]` — channel 0 is a `10 == 10` tie between ids `1` and `2`, so the
   smallest id (`1`) wins.
3. **Mask:** `POST /views/{view_id}/mask` (use the returned id) with
   `{"point_ids":[1]}`. The response has a **new** `view_id`; voxel 0 winners
   become `[2, 2]`, `recomputed_voxels = 1`, and `delta.stored_max_values = 2`
   (`D*C`).
4. **Restore:** `POST /views/{view_id}/restore` using the masked view's id
   with `{"point_ids":[1]}` → another new id; winners return to `[1, 2]`.
5. **Old-view backward:** branch once more from the masked view
   (`mask [2]`), then call `POST /views/{masked_view_id}/backward` with
   ```json
   {"grad_output": [
     {"voxel_index": 0, "grad": [1.0, 2.0]},
     {"voxel_index": 1, "grad": [3.0, 4.0]}
   ]}
   ```
   Even though the newer branch changed voxel 0 to winners `[3,3]`, the old
   masked view still routes both channels of voxel 0 to point `2`:
   `dense_gradients == [[0,0],[1,2],[0,0],[0,4],[3,0]]` (point order 1…5).

### Backward payload formats accepted

* `{"grad_output":[{"voxel_coord":[0,0,0],"grad":[…]}, …]}`
* same with `"voxel_index"` / `"voxel_id"`
* columnar `{"voxel_coords":[…], "grad_values":[…]}`
* positional `{"grad_values":[[…], …]}` aligned to the response's non-empty
  voxel order (or all `frame.num_voxels` frame voxels, empty ones skipped)
* body-level `POST /backward` with `"view_id"`
* mapping `{"gradients_by_voxel": {"0,0,0": […]}}`

Unknown / currently-empty voxel references are ignored by default and listed
under `parse`; pass `"strict": true` to reject them with 4xx.

## Sparse voxel classification and label patches

The annotation frontend keeps predicted labels loaded for one occlusion
view. When the operator switches view, labels are refreshed **in place**
from the max-pool vectors that already exist on the views — no point or
raw-feature data is re-read and no frame-sized tensor is built.

### Convolution semantics

For every **non-empty** output voxel and each of the two layers:

```
out[v] = Σ_direction  W[direction] · input[v + direction]
```

with one **independent matrix per direction** — `center`, `x+`, `x-`, `y+`,
`y-`, `z+`, `z-` (in `D` dimensions: `2·D + 1` directions). A neighbour that
is empty in the view or not part of the frame contributes the zero vector;
it is never padded with state. Layer 1 is followed by **ReLU**, layer 2 keeps
raw logits and takes **argmax**, so an exact score tie resolves to the
**smallest class index**. The first layer is itself only evaluated at
non-empty voxel centers.

### Request

```json
POST /views/{view_id}/classify
{
  "voxel_coords": [[0,0,0], [1,0,0], [2,0,0]],
  "weights": {
    "layer1": {"center": [[…]], "x+": [[…]], "x-": [[…]],
               "y+": [[…]], "y-": [[…]], "z+": [[…]], "z-": [[…]]},
    "layer2": {"center": [[…]], "x+": [[…]], "x-": [[…]],
               "y+": [[…]], "y-": [[…]], "z+": [[…]], "z-": [[…]]}
  }
}
```

Weights also accept a positional list of `2·D+1` matrices (in the canonical
direction order returned under `weights.direction_order`) or one shared
matrix broadcast to every direction; missing directions default to a zero
matrix. Layer-1 matrices are `[C_in, C_hidden]` where `C_in` equals the
frame's pooled-vector channel count; layer-2 matrices are `[C_hidden, C_out]`
with `C_out` the number of classes.

### Label patch between two views (including sibling branches)

Add `compare_view_id` with another view of the **same frame**. The two views
need not be parent/child — diffing two branches that both descend from the
root works. The response reports the from/to view ids and, on the query
coordinates only:

* `patch` / `changes`: entries of kind `added` (no label in the old view,
  one in the new), `changed` (same voxel, new class) or `removed` (the voxel
  became empty); each carries `old_label` / `new_label` and logits.
* `labels`: the complete new-view label table on the query coordinates.
  Applying the patch to the previously loaded labels must equal this table;
  `replay_matches_direct` is the server-side self-check of that invariant.
* `skipped_voxel_coords` / `counts.skipped`: outputs whose two-layer support
  (non-empty positions **and** pool vectors) is identical in both views, so
  the convolution was not re-run.
* `inference_stats`: per-view state lookups, layer-1 evaluations/cache hits
  and the support size (25 positions per output in 3-D), demonstrating that
  inference stays inside the query support rather than expanding the frame.

Voxels that are empty in the queried view, or coordinates that are not frame
voxels at all, carry no output and are listed separately under
`empty_query_voxel_coords` / `missing_query_voxel_coords`.

### Demonstrating in `/docs`

1. Call `POST /demo/classification` once. It builds a 3-D frame with an
   occludable face neighbour and an isolated far voxel, derives two sibling
   occlusion branches, and runs 16 self-checks (reference equivalence,
   added/changed/removed events, skip optimization, replay-equals-direct,
   smallest-index tie break, no whole-frame expansion). The returned
   `demo_request` is a ready-to-paste body for the classify endpoint.
2. On `POST /views/{view_id}/classify` choose the **single_view** example to
   classify one view, or **label_patch** (set `compare_view_id`) to receive
   the in-place patch described above.
3. The full click-through also runs over HTTP via
   `python scripts/demo.py http://localhost:8000` (chapter [6]).

## API surface

| Method & path | Purpose |
| --- | --- |
| `POST /pointclouds` (`/point_clouds`, `/frames`, `/upload`, `/api/v1/…`) | Upload frame + initial view |
| `GET /pointclouds`, `GET /pointclouds/{frame_id}` | List / frame detail with voxel membership |
| `GET /views`, `GET /views/{view_id}`, `GET /views/{view_id}/output` | View metadata + resolved forward output |
| `POST /views/{view_id}/mask` · `/restore` · `/edit` | Delta edits → new view + full output |
| `POST /pointclouds/{fid}/views/{initial|latest|id}/mask|restore` | Frame-scoped edits (`initial` alias) |
| `POST /mask` · `/restore` · `/edit` | Same, with `view_id` in the JSON body |
| `POST /views/{view_id}/backward` · `POST /backward` | Sparse / dense point gradients |
| `POST /views/{view_id}/classify` · `POST /classify` · `POST /pointclouds/{fid}/views/{ref}/classify` | Sparse two-layer voxel classification; add `compare_view_id` for an in-place label patch |
| `POST|GET /demo/walkthrough` · `POST|GET /demo/classification` | Self-checking scenarios |
| `GET /health` · `GET /stats` | Liveness and cumulative recompute counters |

View references accept `3`, `"3"`, `"v3"`, `"view-3"`, `"view_003"`.

## Project layout

```
app/core.py               # Frame/View/Store engine, NumPy pooling, delta resolution
app/classification.py     # sparse two-layer voxel classifier + label patch + skip logic
app/parsing.py            # tolerant request parsing (multiple JSON shapes)
app/responses.py          # JSON serialization (pooling, gradients, classification)
app/demo.py               # deterministic self-checking pooling walkthrough
app/demo_classification.py# classification walkthrough with a brute-force reference
app/main.py               # FastAPI routes + OpenAPI examples
scripts/demo.py           # stdlib-only HTTP demo for docker compose
tests/                    # 62 engine + HTTP tests
Dockerfile docker-compose.yml requirements*.txt
```

## Verification results

Executed in the delivery environment with Python 3.11 and the pinned
dependencies installed into an isolated local target directory (no Docker
daemon/CLI exists in this build sandbox, so the image itself was not built
here):

* `pytest -q` → **62 passed** (37 pre-existing pooling/backward tests plus
  25 new classification tests covering reference equivalence, ReLU
  placement, tie-break, empty/missing neighbours, added/changed/removed
  patches, sibling branches, the skip optimization and no-whole-frame
  inference).
* Live `uvicorn` server driven over real HTTP:
  `python scripts/demo.py` → **18/18 checks passed** (chapter [6] exercises
  the occlusion-neighbour label patch end to end);
  `POST /demo/classification` → **16/16 self-checks passed**;
  `POST /demo/walkthrough` → **14/14 self-checks passed**.
* A manual end-to-end run confirmed that applying the returned patch
  (`added`/`changed`/removed`) to the labels loaded on the old view yields
  exactly the labels of a direct classification on the new view, including
  cross-branch diffs and skipped, unchanged outputs.
* Randomized differential test vs. an independent brute-force Python
  implementation over **40 random clouds** (2-D and 3-D, 2–5 input/hidden/
  class channels, random occlusions): every label and logit and every patch
  replay matched exactly.
* Validation paths return the documented 4xx codes
  (`WEIGHT_SHAPE_MISMATCH`, `DIRECTION_KEY_UNKNOWN`, `MISSING_LAYER_WEIGHTS`,
  `QUERY_REQUIRED`, `QUERY_COORD_DIM_MISMATCH`, `VIEW_FRAME_MISMATCH`,
  `VIEW_MISMATCH`); `/docs` and `/openapi.json` serve the new endpoints with
  prefilled examples.
* `docker-compose.yml` parses as valid YAML with its healthcheck intact; the
  image `HEALTHCHECK` one-liner was executed successfully against a live
  server; the local dependency directory is excluded via `.dockerignore`,
  and the application imports cleanly with only the `requirements.txt`
  runtime set on `PYTHONPATH`.

## Known limitations / unfinished items

* **Docker Compose was not actually launched here** — this sandbox has neither
  the `docker` CLI nor a daemon socket. The Compose file, Dockerfile and
  healthcheck are provided and statically/dependency verified;
  `docker compose up --build` must be confirmed on a Docker-capable host. The
  Dockerfile already copies the `app/` and `scripts/` trees, so the new
  classifier ships without an image change beyond a rebuild.
* Storage is **in-process memory only**; there is no persistence,
  authentication or multi-tenancy (frame ids are sequential). Restarting the
  container loses state. This matches the interactive training-session scope.
* Delta-chain resolution cost grows with lineage depth for full-output
  assembly; very long chains could be accelerated with periodic snapshots
  (not needed for correctness, and per-edit recompute itself stays O(dirty)).
* The full dense `N×C` backward matrix is omitted by default for large clouds;
  force it with `?dense=true` if your client wants point-aligned dense grads.
* Coordinates are integer lists (any dimension ≥ 1); dict-style `{x,y,z}`
  coordinates are not parsed.
* The classifier uses face (Manhattan-distance-1) neighbours per layer, giving
  a two-layer receptive field of Manhattan distance 2; larger kernels or
  diagonal neighbours are not modeled. Weights are supplied per request and
  results are memoized only within that request (no cross-request weight or
  activation cache), which keeps the API stateless and deterministic.
