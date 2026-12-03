# Architecture & Module Guide (`phone-texture-preprocessor`)

This document separates **active production entrypoints**, **core vision-math modules (treat as high-risk / do not rewrite blindly)**, and **legacy / historical contract modules** so engineering & QA teams can integrate and maintain the repository safely.

---

## 1. Active Production Entrypoints

| Layer | Module / Command | Purpose |
| :--- | :--- | :--- |
| **CLI** | `phone-texture auto` ([cli.py](phone_texture/cli.py)) | Unified end-to-end 6-view batch/single processing (supports `--config`, `--qa-gate`, `--qa-thresholds-json`) |
| **CLI (QA)** | `phone-texture qa` ([cli.py](phone_texture/cli.py)) | Standalone 5-dimension visual pixel Post-QA (`PASS / REVIEW / FAIL`, attribution & review boards) |
| **CLI (Schema)** | `phone-texture config-schema` ([cli.py](phone_texture/cli.py)) | Export JSON Schema / default `phone-texture-config/v1` template or validate external config files |
| **Python API (Pro / ProMax)** | `phone_texture.automatic.run(...)` ([automatic.py](phone_texture/automatic.py)) | Main batch orchestrator (spawn worker pool, `SkuTask` typed tasks, defaults aligned with CLI: `protection_policy='none'`, `review_fallback='preserve-source'`, `lighting_profile='accepted-shadow-lift-v2'`) |
| **Python API (Standard 17)** | `phone_texture.iphone17_batch.run(...)` ([iphone17_batch.py](phone_texture/iphone17_batch.py)) | Batch orchestrator for standard glass-back `iphone17` |
| **Python API (Post-QA)** | `phone_texture.post_qa.assess_batch(...)` ([post_qa.py](phone_texture/post_qa.py)) | Automated 5-dimension QA scorer & 4-panel visual review board renderer |
| **Runtime Config** | `phone_texture.runtime_config` ([runtime_config.py](phone_texture/runtime_config.py)) | Strictly validated `phone-texture-config/v1` (102 configurable knobs across 7 sections, `config_schema.json`) |

### Packaging & Self-Contained Engines (`phone_texture/_engines/`)
All runtime engines live inside the installed Python package under `phone_texture/_engines/`:
- `segmentation.py`, `geometry_postprocess.py`, `precise_geometry.py` — BiRefNet_dynamic cutout, stand removal, alpha-safe deskew & tight crop
- `harmonize_aluminum.py` — Source-coordinate Lab lighting harmonization (aluminum)
- `match_uv_seams.py`, `extract_uv_seams.py` — Inset UV seam continuity matching
- `composite_highlights.py`, `composite_natural_highlights.py`, `finalize_restore.py` — Stainless highlight compositing

Built wheels (`pyproject.toml`) package **only** `phone_texture*`, `phone_normalizer*`, and `texture_alignment*` (never `scripts/` or `skills/`). The files under `skills/*/scripts/` and `scripts/{segmentation,geometry_postprocess,precise_geometry}.py` are thin backward-compatible shims delegating to `phone_texture._engines.*`.

---

## 2. Core Vision-Math Modules (High Physical Complexity — Do Not Rewrite Blindly)

These modules encode physical lightbox edge cases (stand adhesions, clipped orange hue collapse, dark lens cavities, macro cast shadows, low-contrast silver antenna strips) backed by 1,380+ regression tests:
- **Geometry & Registration**: `auto_geometry.py`, `bottom_rectify.py`, `bottom_alignment.py`, `face_perspective.py`, `back_canvas.py`, `back_geometry.py`, `back_lens.py`, `view_recognition.py`
- **Material & Lighting**: `auto_material.py`, `shadow_lift_profile.py`, `camera_metal.py`, `rear_shadow.py`, `lens_exterior.py`, `flash_lip.py`, `rear_rim_spots.py`, `lighting_review.py`, `_engines/harmonize_aluminum.py`
- **Structure & Seams**: `auto_structure.py`, `antenna_material.py`, `side_material.py`, `frame_seams.py`, `frame_end_color.py`, `_engines/match_uv_seams.py`
- **iPhone 17 Glass-Back Profile**: `iphone17.py`, `iphone17_material.py`, `iphone17_structure.py`, `iphone17_buttons.py`, `iphone17_port.py`, `iphone17_back_finish.py`, `iphone17_model_finish.py`, `iphone17_review.py`

> **Guideline**: Tune parameters via `runtime_config` (`phone-texture-config/v1`) or add surgical fixes with paired tests; avoid rewriting internal pixel/Lab math from scratch.

---

## 3. Desktop Shell vs Server Deployment Boundary

- **`phone_texture/web_app.py`** is a **local macOS browser workshop shell** (uses macOS `osascript` folder picker, `open`, and `/tmp/phone-texture-global-processing.lock` R9 process-tree guards).
- For **Linux / containerized backend deployment**, integrate directly with `phone_texture` CLI (`phone-texture auto` / `phone-texture qa`) or Python API (`automatic.run`, `iphone17_batch.run`, `post_qa.assess_batch`) — do not deploy `web_app.py` as a production web server.

---

## 4. Legacy & Historical Contract Modules

Kept intact for backward-compatible tests and historical audit replay; **not part of the active automated production pipeline**:
- **Legacy manual/desktop workflows**: `workflow.py`, `desktop.py`, `native_desktop.py`, `scripts/phone_normalizer_gui.py`, CLI subcommands `start`, `run`, `status`, `standardize`, `deskew`, `approve-geometry`, `prepare`, `apply`, `gui`
- **Legacy packages (retained for shared helpers & tests)**: `phone_normalizer/` (still supplies `Normalizer` wrapper used by `automatic.py`), `texture_alignment/` (still supplies seam-aligned warping primitives used by `structure_review.py` / `iphone17_structure.py`)
- **Opt-in / historical review branches**: `side_candidate_*.py` (opt-in `--side-candidate-review`), `saved_review*.py` & `review_bundle.py` (explicit `--saved-review-manifest` replay)
- **Historical R6/R7 bottom-paper boundary contract modules** (reachable only via direct contract tests or legacy `protection_policy='sticker_only'`): `bottom_paper_audit.py`, `bottom_paper_closure.py`, `source_material_bridge.py`, `source_contour_core.py`, `material_cross_edge.py`, `resolved_bottom_material.py`, `closed_paper_lighting.py`, `iphone17_paper.py`
- **Historical ad-hoc verification scripts**: `scripts/regression_*.py`

---

## 5. Versioning Convention

- `phone_texture.__version__` / `pyproject.toml` (`1.6.x`): Python engine & bundled Codex skill package version.
- `phone_texture.__app_version__` / GitHub Release tags (`v0.2.x`): Six-view Workshop product release version.
