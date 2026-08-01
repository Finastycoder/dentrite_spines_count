---
name: dentrite-spines-v3
description: End-to-end raw-image workflow for Golgi-stained dendritic spine density analysis. Use for 60x OIR/TIFF images, irregular CA1/CA3/DG/Ect/PRh ROI review in Cycle mosaics, marker-free dendrite selection, blinded point-level spine review, path-aware detector validation, dendrite length measurement, Excel-compatible density, QC, or updating the combined successor to dentrite_spines and dentrite_spines_scale.
---

# Dendrite Spines v3.1

## Runtime Quick Start

Use the unified launcher from the installed skill directory. On Windows PowerShell:

```powershell
$skill = "$env:USERPROFILE\.codex\skills\dentrite-spines-v3"
python "$skill\scripts\dentrite_spines.py" doctor
python "$skill\scripts\dentrite_spines.py" init `
  --dataset-root "D:\path\to\raw-images" `
  --project-root "D:\path\to\raw-images\dendrite_spines_v3_1" `
  --atlas "D:\path\to\mouse-brain-atlas.pdf"
```

When TIFF metadata does not contain a trustworthy physical scale, pass a measured value such as
`--pixels-per-um 4.8272`. This value means pixels per micrometer, not micrometers per pixel.
It overrides TIFF placeholder metadata and fills missing calibration; OIR physical metadata remain authoritative.

Run each module through the same launcher:

```powershell
python "$skill\scripts\dentrite_spines.py" roi-prepare --project "D:\path\to\project"
python "$skill\scripts\dentrite_spines.py" roi-serve --project "D:\path\to\project" -- --port 0
python "$skill\scripts\dentrite_spines.py" neuron-prepare --project "D:\path\to\project"
python "$skill\scripts\dentrite_spines.py" neuron-serve --project "D:\path\to\project" -- --port 0
python "$skill\scripts\dentrite_spines.py" deduplicate --project "D:\path\to\project"
python "$skill\scripts\dentrite_spines.py" spine-prepare --project "D:\path\to\project"
python "$skill\scripts\dentrite_spines.py" spine-serve --project "D:\path\to\project" -- --port 0
python "$skill\scripts\dentrite_spines.py" validate --project "D:\path\to\project"
python "$skill\scripts\dentrite_spines.py" export-reviewed --project "D:\path\to\project"
```

`--port 0` selects an available local port and prints the URL. The server process must be
started again after a reboot; the review state is stored on disk and is not lost.

Use this skill as one workflow with two required modules:

1. Brain-region or single-field ROI recognition and human review.
2. Marker-free dendrite selection, blinded point-level spine review/model improvement, centerline length, density, QC, and export.

V3 replaces the old split `dentrite_spines` and `dentrite_spines_scale` workflows. Never multiply counts or densities by a fitted scale factor. The only permitted calibration is image/model threshold selection against representative held-out data.

## Non-Negotiable Rules

- Production inputs are unmarked raw microscopy images. Colored ImageJ dots and numbers may define historical validation truth but must never be production features.
- Prefer raw `.oir`; use TIFF only when OIR is unavailable.
- Use `density = raw_spine_count / dendrite_length_um * 1000` exactly.
- Keep `correction_factor=1.0` for counts and densities.
- Do not use condition, mouse, or brain region as detector or threshold inputs.
- Require reviewed ROI JSON for Cycle keys. Fail closed on a missing ROI.
- Require a completed human-guided dendrite review for every key. Module 2 may use only refined paths generated from freehand guides and retained in a confirmed region's selected set.
- When panels repeat the same field or focus series, require a signed cross-panel unique-neuron sidecar before Module 2. Iterate its included candidate IDs rather than every selected path; bind downstream caches to the sidecar hash.
- Treat a spine model marked `production_ready=false` as QC/manual-review proposal generation only. Never let sidecar metadata promote a rejected checkpoint.
- Treat ROI edges, mosaic seams, folds, vessels, and elongated texture as possible false backbones even when a spine CNN assigns high scores.
- Leave rows blank when acceptable dendrites are unavailable. Do not manufacture ten results.
- Never overwrite the manual workbook. Only overwrite an explicitly named auto workbook after cache and formula audits pass.

## Module 1: ROI Recognition And Review

1. Inventory folders and workbook labels.
   - Parse mouse, condition, 60x field/slice, Cycle status, and CA1/CA3/DG/Ect/PRh.
   - Ignore dorsal/ventral and left/right tokens as biological grouping variables when the user has declared them technical repeats. Preserve the original folder text for provenance.
   - Exclude 10x inputs when the analysis request is 60x-only. Treat every raw OIR in an eligible folder as a separate review panel until duplicate review is complete.
   - Match labels to `(folder, region)` keys.
   - Treat duplicated CA1/CA3/DG annotated TIFFs from one Cycle folder as one raw mosaic with separate region ROIs.

2. Propose irregular ROIs.
   - Use prior accepted user polygons, visible coronal hippocampal morphology, and the supplied coronal atlas.
   - Do not use colored marker positions to propose boundaries.
   - For a single-region Cycle field, the folder region label identifies the intended target and the initial polygon follows the valid acquisition/mosaic footprint. Do not crop the region to only the sharpest local texture block; sharpness is a review-priority signal, not a brain-region boundary.
   - For a similarly oriented CA1/CA3/DG multiregion coronal mosaic, use the deduplicated reviewed-polygon spatial prior with winner-takes-pixel assignment so proposals are distinct and nonoverlapping. This prior is low confidence and cannot replace review.
   - For Ect and PRh, use the coronal atlas relationship (Ect generally dorsal to PRh, PRh dorsal/lateral to LEnt) as an anatomical prior. A locally cropped 60x single-region OIR usually cannot reveal the atlas boundary by itself; propose its acquisition footprint and require human correction.
   - If a multiregion combination has no reviewed prior, emit an explicit empty/manual-required ROI instead of copying the same full-frame polygon to every region.

3. Require canvas review.
   - Put every new or uncertain proposal in the interactive HTML canvas.
   - Save corrected polygons in original-image coordinates as `*_latest.json`.
   - Preserve folder, region, source image, polygon points, original dimensions, and review provenance.
   - Use the established Module-1 review UI pattern for all future datasets:
     - full-resolution overview canvas with a fixed, independently scrollable region list;
     - readable text and controls at ordinary desktop scaling;
     - every matched source OIR/TIF must be available even when automatic detection found nothing;
     - fit/1x/1.5x/2x/3x whole-image zoom, a mouse-centered magnifier, left-drag drawing, and right-drag panning;
     - one freehand stroke per intended dendrite, with undo, per-stroke delete, and per-image clear;
     - magenta for unresolved freehand guides, blue for retained refined paths, and orange for excluded refined paths;
     - refined centerlines offset from the neurite and sufficiently translucent to keep raw morphology visible;
     - clicking a refined path locks a large persistent local-detail window with default 3x original-pixel display, 2x/3x/4x controls, and adjacent retain/exclude buttons;
     - explicit close control and Escape support;
     - per-region confirmation, autosave, timestamped history, and restoration of freehand guides and refined draft selections.
     - confirming a region saves immediately and advances to the next review key.
     - lock navigation, drawing, filters, and the confirm action while a save is in flight; bind the response to the image ID captured before the request. Never update state through a mutable current-image pointer.
     - serialize server writes, use unique temporary files, validate polygon bounds/area/self-intersection, and block direct static access to review-state files.

4. Propose and review dendrites only after ROI review.
   - Cycle: reviewed polygon is mandatory.
   - Single field: explicit full-field/single-region acceptance is sufficient.
   - When no validated image selector is available, start with human freehand guides. Never substitute geometric ranking for a failed image model.
   - A future automatic selector must first generate high-recall image-ridge proposals, then score a path-aligned signal/local-contrast/edge ribbon with local context. Mouse, condition, region, candidate count, length, angle, straightness, and geometric quality score are forbidden model inputs.
   - Do not reuse the historical 780 geometric candidates as the proposal pool; their recall against accepted human paths is inadequate.
   - Display validated automatic suggestions as green offset dashed paths in an explicit `pending` state. A click opens the persistent detail window with adjacent accept/reject actions.
   - Accepting a suggestion creates an `auto-<suggestionId>` guide, runs the current `v3-guided-ridge-dp-2` image snap, adds the refined path to the blue selected set, and stores `accepted`. Rejecting stores `rejected` without creating a guide.
   - Never auto-accept a proposed neuron. Allow the reviewer to skip remaining pending suggestions when confirming the region.
   - Preserve manual freehand drawing, image-driven refinement, per-path retain/exclude, and unlimited accepted paths alongside automatic suggestions.
   - The reviewer zooms and pans each matched source image, then draws approximately along any additional clearly visible target shaft.
   - Prefer clear, continuous, comparatively straight shafts with visible spines. Avoid obvious focus loss, crossings, abrupt turns, vessels, folds, seams, and ambiguous branch changes.
   - One stroke represents one intended measurement path. Delete and redraw an ambiguous stroke rather than extending it through a crossing.

5. Refine and review human-guided paths.
   - Search only inside a narrow corridor around each freehand stroke; never rank or select across the whole image.
   - Treat the freehand stroke only as a corridor hint. Resample it, suppress hand tremor and accidental sharp corners at a physical scale, then snap it onto the nearby dark tubular ridge with a smooth dynamic program that penalizes sudden jumps to adjacent neurites.
   - Smooth the image-snapped centerline again at a smaller physical scale. The measured path is the refined image-driven centerline, never the literal mouse trace.
   - Generate a detail crop and wider context crop for every refined path. Do not run or display spine counts before region confirmation.
   - Store original-pixel guide points, refined path points, source image, overview index, algorithm version, and a stable candidate ID.
   - The reviewer confirms the refined centerline and final blue selected set. Orange refined paths are excluded from Module 2.
   - New refined paths are retained by default. Do not cap selected paths at the workbook's historical 5/10 label slots; every blue path is a biological measurement input.
   - Modifying any selection clears that region's confirmation until it is confirmed again.
   - Bind the review state to the complete guided image-manifest SHA256 and each candidate's refinement algorithm version.
   - Preserve individually reviewed `v3-guided-ridge-dp-1` paths unless the reviewer redraws or re-runs them. All new or re-refined paths use `v3-guided-ridge-dp-2`; unknown or unsigned algorithm versions block Module 2.
   - Any unrefined guide, unconfirmed region, foreign candidate ID, changed image set, or unsupported refinement algorithm must block Module 2.
   - A changed spine CNN does not invalidate neuron identity review, but it invalidates module-2 measurement caches.

## Module 2: Raw Spine Density

### Recognition Architecture

- V3 is a hybrid image-recognition workflow, not a single threshold pipeline and not an end-to-end YOLO/U-Net system.
- Classical processing supplies robust percentile normalization, multiscale DoG/Frangi responses, local maxima, ROI/path masks, centerline geometry, physical length, and same-side structured deduplication.
- Deep learning supplies local appearance decisions: the historical `TinySpineCNN` uses `33 x 33` patches; the reviewed-truth head is a randomly initialized PyTorch CNN using shaft-oriented `65 x 65` four-channel patches and classification/localization heads.
- Module-1 CA1/CA3/DG ROI proposals currently use normalized manual-ROI priors plus classical image processing and mandatory polygon review; they are not U-Net segmentations. The optional neuron ribbon CNN is disabled because grouped validation failed.

### Gate Model And Freeze Inputs

1. Freeze the complete Module-1 state and record its SHA256 before generating any spine point.
   - For repeated fields, freeze the cross-panel identity audit as part of Module 1. Keep the human state immutable, retain one sharper representative per verified identity cluster, and preserve uncertain pairs for QC.
2. Require checkpoint/sidecar agreement for model SHA256, patch size, NMS, density correction, and `production_ready`.
3. Load an unvalidated checkpoint only with an explicit QC/manual-review override. Production workbook export must fail closed.
4. Recompute point coordinates and scores from raw images along the frozen centerlines. Require every replayed count to equal the signed aggregate cache before review assets are published.

### Run Blinded Spine Review

1. Start with a prespecified 90-dendrite pilot, not all points in the dataset:
   - all 30 single-field dendrites;
   - all 30 mouse-626 Cycle dendrites;
   - 30 other Cycle dendrites, two per `mouse x region` stratum.
2. Keep condition, mouse, region, source path, numeric score, threshold, risk probability, and sampling stratum out of the public manifest and UI. The UI may display only the required review mode and blinded point queue; never expose the numeric reason or biological metadata.
3. Reuse the established desktop review interaction model:
   - fixed independently scrollable item list and one dendrite crop at a time;
   - default 3x original-pixel view with fit/2x/3x/4x and scroll/pan;
   - thin hollow rings that do not cover morphology;
   - cyan raw AI points, magenta manual additions, orange removals, and a thin translucent centerline;
   - whole-dendrite accept, point toggle/delete, add, move, undo, note, and `route_to_module1`;
   - confirm-and-next, autosave, timestamped history, and explicit save errors.
   - use left click on an existing ring to delete/restore it, right click on image background to add a point, and left long-press plus drag to move an existing point; keep mode buttons as accessible alternatives;
   - keep undo and the main review buttons in the upper toolbar, and bind Enter to confirm-and-next when the note field is not focused.
4. Preserve raw AI points immutably. Store removed IDs, moved coordinates, added points, and final status as edits; derive the reviewed point set.
5. Route a bad centerline to Module 1. Do not count it as zero and do not repair neuron identity in Module 2.
6. Export pilot labels and reviewed measurements separately. Do not write pilot-reviewed values into the production workbook.

### Triage Human Review Workload

1. Build a signed triage sidecar only after the reviewed-spine model, manifest, and frozen centerlines are fixed. Missing, stale, unsigned, or malformed triage data must fall back to full review for every dendrite.
2. Predict review workload only from local image/path evidence: mapped-candidate fraction, reviewed-head score boundary, five-perturbation stability, shaft contrast, focus, saturation, and predicted offset stability. Mouse, condition, region, acquisition mode, count, density, folder, source path, and absolute coordinates are forbidden inputs.
3. Validate a learned low-risk rank with the same nested acquisition-family design as the detector. Enable a quick tier only when nested OOF AUC is at least `0.65`, the quick tier contains nonzero items, its major-count-error rate is at most `0.15`, and an independent unknown-image batch passes the same gate. Never reverse a failed score or fit it to group means.
4. When quick routing fails, disable it. Route hard image/path outliers to full review; route the remainder to focused review. Focused review still requires scanning the entire dendrite for missed spines. It only highlights likely false-positive old points to reduce search and clicking.
5. Calibrate the point queue on a disjoint acquisition-family fold to recover at least `0.80` of manually removed raw points. This is a review-priority queue, not an automatic deletion list. Stable-looking points remain visible at lower opacity.
6. Keep automatic addition cues disabled unless their own grouped precision/recall gate passes. A poor addition model cannot be compensated by widening the candidate pool in the UI; the reviewer must inspect the full image for missing spines.
7. Promote a deterministic blinded `15%` of focused items to full review. Do not disclose which items are audits. Audit failures trigger broader review for the new acquisition batch.
8. The review UI must retain 3x default magnification, independently scrollable list, status and review-mode filters, previous/next disputed-point navigation, whole-image context, one-click confirm-and-next, atomic autosave, and explicit save errors.
9. During an unfinished batch, default the page to pending items. Sort full-review items before focused items and, within a tier, show dendrites with more advisory disputed points first. Completed items must remain available through the status filter.

### Improve The Detector From Reviewed Truth

1. Canonicalize the completed point review before learning. Verify the frozen state, manifest, private map, every review asset, raw-point IDs, and final-point derivation by SHA256. Preserve raw points and edit operations; never rewrite reviewed truth into the raw list.
2. Generate one high-recall multiscale candidate pool along each frozen centerline. Match final reviewed heads one-to-one within `5 px`; label candidates beyond `7 px` as negatives and leave the ambiguous band unlabeled. Treat explicitly removed raw points as hard negatives. Keep additions, deletions, and moves as distinct supervision rather than converting net count change into a target count.
3. Learn directly from shaft-oriented image content. The current reviewed head uses randomly initialized `65 x 65` four-channel patches: source-normalized inverted intensity, multiscale DoG, shaft mask, and signed shaft distance. It predicts spine probability plus tangent/normal head offset. Do not load the historical CNN, its score, count, density, condition, mouse, region, folder, source path, or absolute coordinates as model features.
4. Model shaft-neck-head attachment and assign every candidate to exactly one reviewed centerline. Keep candidates on both shaft sides. Duplicate suppression may merge only candidates on the same dendrite and same side when both refined-head distance and path-arc distance are small; never suppress opposite-side heads merely because they are close in Euclidean space.
5. Split by complete acquisition family. Group all dendrites from the same source, every multi-OIR panel in the same folder, and all known repeated-focus or near-duplicate Cycle series. Freeze the item-to-family map and its SHA256 before training. In each outer fold, train on training families, select retention/addition/localization settings on a disjoint calibration-family fold, then evaluate the untouched test families once.
6. Calibrate existing-point retention and automatic addition separately. Disable an action class when no nontrivial calibration threshold passes its prespecified grouped gate. A validated deletion/retention head does not validate additions or moves. When localization is disabled, preserve an accepted raw point at its original coordinates; candidate snapping is not an implicit movement action.
7. Report candidate coverage, point precision/recall/F1 at `3/5/6.5 px`, item count MAE/bias, density MAE/bias, single-field/Cycle strata, source macro metrics, localization error, and acquisition-family bootstrap intervals. Evaluate moves on both manually moved targets and every retained no-move raw point; use paired per-point improvement and family-bootstrap bounds. Compare with the frozen raw proposal baseline; never tune against Shocked/Unshocked direction or CA1/CA3/DG means.
8. Require at least `0.02` absolute 5-px F1 improvement over the raw baseline, a positive family-bootstrap lower bound, non-worse count MAE and absolute count bias, adequate candidate coverage, and independent unknown-image validation before automatic actions or workbook export. No scale factor is permitted.
9. Bind OOF predictions to the candidate dataset with dataset SHA256, candidate-ID or candidate-array SHA256, split-map SHA256, gate-spec SHA256, and code SHA256. Verify that every fold's training, calibration, and test family sets are pairwise disjoint and that outer test folds cover every frozen family exactly once.
10. If any gate fails, keep the checkpoint `production_ready=false`; use scores only to order or highlight candidates in the blinded spine-review UI. The reviewer must confirm the final points. Do not silently lower the addition threshold, introduce group-specific thresholds, or write model-only values to Excel.

### Iterate From A Partially Reviewed Pilot

Use this only to reduce the remaining review workload. It does not make the detector production-ready.

1. Freeze and hash the current review state before learning. Back it up, treat every completed item as immutable, and keep every unreviewed item `pending` after pre-correction.
2. Split validation by complete source image or acquisition batch. All dendrites and points from one `sourceFile` stay in the same fold. `sourceFile` is a split key only, never a model input.
3. Learn separate decisions for existing-point retention and new-candidate plausibility. Do not infer a count multiplier from the net count change.
4. Weight source images, dendrites within each source, and points within each dendrite equally. Otherwise a long or point-rich dendrite can dominate a small active-learning batch. Use the source identifier only for grouped splitting and weighting, never as a prediction feature.
5. For a small incomplete first batch, compare two temporary review aids by complete-source OOF validation. The compact baseline may use CNN score or acquisition-threshold margin, centerline distance, local DoG z-score, bridge and connector continuity, local-intensity-normalized Hessian blobness, attachment geometry, and explicit local risk tags. The shaft-aware deep alternative uses randomly initialized `65 x 65` four-channel oriented patches: source-normalized inverted intensity, multiscale DoG, shaft mask, and signed shaft distance. Any model family chosen after inspecting the current batch remains advisory-only until a new frozen acquisition batch validates it. Do not input mouse, condition, region, count, density, folder, source path, or absolute coordinates.
6. Treat actual `addedPoints` as addition truth. A human-moved raw point remains localization supervision and must not be relabeled as a missing-spine addition. Keep explicitly removed raw points as retention negatives.
7. Generate additions from a high-recall multiscale local-maximum pool, then validate suggestion precision out of fold. Disable additions when no nontrivial threshold reaches the prespecified precision gate. Never widen the path corridor to absorb evidence outside a bad centerline; route that item to Module 1.
   - An adjacent dark dot is not a spine merely because it is close. Learn continuous neck evidence from shaft to head, connector gap/run fractions, attachment intensity, and ownership relative to the current centerline.
   - When several peaks share the same shaft side, nearly the same path-arc attachment, and the same radial direction, treat them as a possible single protrusion with duplicate peaks. Do not hard-collapse them without validated instance evidence.
   - When nearby protrusions have distinct attachment roots or directions, preserve them as separate candidates even if their head distance is below the historical Euclidean NMS radius.
8. Require both pooled leave-one-source-out precision and a source-bootstrap precision lower bound before any pending-item auto-delete or auto-add. Treat `near_other_centerline` as a learned ownership-risk feature, not automatic protection and not an automatic deletion rule.
9. Do not auto-move points until grouped validation supports localization independently from classification. Human moves often shift from a local intensity maximum toward the shaft-neck attachment and cannot be reproduced by simple peak snapping.
10. When an action gate fails, leave pending edits unchanged and use its score only for an advisory disputed-point queue. Calibrate the queue separately for at least `0.80` held-out removal recall, report point and source-macro precision/recall plus queue fraction, and do not present a cue as an automatic deletion. Require a whole-image human scan and an explicit action for every dendrite.
11. Write a signed proposal against the frozen state, dry-run it, and atomically merge only pending-item edit fields. Reject a stale state hash, foreign point ID, changed manifest, non-pending target, or any attempted change to a training/completed item.
12. Keep the provisional corrector `productionReady=false`. Its pre-corrections or advisory cues are reviewer starting points, not reviewed truth and not workbook inputs. Retrain after each sufficiently large new reviewed batch using the same grouped gates.

### Preprocess

1. Read OIR/TIFF as grayscale and conservatively project only simple grayscale stacks.
2. Detect dark Golgi signal on bright background and invert once.
3. Normalize robustly with image percentiles. Do not remove or inpaint marker colors in production.
4. Crop Cycle data to the accepted ROI bounding box and zero pixels outside the polygon.

### Propose Dendrite Backbones

1. Use Frangi vesselness for marker-free centerline proposals.
2. Use a separate positive high-pass mask for width, foreground occupancy, and contrast QC.
3. Skeletonize, prune short terminal twigs, and take the weighted minimum-spanning-tree diameter as the main trunk of a multi-endpoint component.
4. Merge nearby collinear fragments only when:
   - endpoint gap is at most `10 um`;
   - tangent cosine is at least `0.45`;
   - merged straightness is at least `0.70`;
   - merged physical length stays in range.
5. Smooth the centerline at approximately `4 um` while preserving both endpoints. This removes spine-scale skeleton zigzags; it is not a length scale factor.
6. Reject soma, thick bundles, crossings, excessive side topology, low contrast, edge artifacts, and implausible lengths.

### Large Cycle ROIs

- Use a downsampled image only for backbone proposal:
  - crop `<=10 MP`: factor 2;
  - `>10 MP` and `<=18 MP`: factor 3;
  - `>18 MP`: factor 4.
- Map accepted paths back to full resolution for length and CNN spine inference.
- Keep the best 60 geometric proposals, preselect 30 for CNN using raw peak density and geometry, and cap each proposal at the strongest 1000 response candidates.
- The top-1000 cap retained about 97.9% of training positives.

### Count Spines

1. Load only stable, human-guided refined paths retained in each confirmed region's selected set. Never rerun whole-image ranking to replace excluded paths.
2. The current TinySpineCNN baseline generates QC review points using local intensity-response maxima and two-channel `33 x 33` patches.
3. Its historical fixed `6.5 px` NMS and acquisition thresholds are reproducibility settings, not validated production defaults:
   - reviewed Cycle ROI: `0.450`;
   - single-field OIR/TIFF: `0.650`.
4. Use a validated path-aware replacement model for production only after its checkpoint passes the gates above. A rejected reviewed-truth head may rank candidates for blinded human review but may not alter final counts automatically.
5. Threshold and suppression operate on image/path evidence. They are not count multipliers and may not be tuned separately by condition, mouse, or region.
6. Single-field selection may take multiple non-overlapping dendrites from one image when the workbook has more labels than images.

### Measure And Export

- Cycle candidate length range: normally `15-60 um` after full-resolution smoothing.
- Single-field range: normally `15-100 um`.
- Write raw count to B/K/etc., raw length to H/Q/etc., and an Excel formula `count/length*1000` to I/R/etc.
- Existing template slots receive the first matching measurements. Every additional retained path must still be measured and exported to `All_Guided_Dendrites` and QC CSV for complete statistics.
- Leave intermediate measurement columns blank.
- Store raw and calibrated-compatible aliases in QC, but aliases must equal raw values and `correction_factor` must equal `1.0`.
- Record candidate ID, review decision, review-state SHA256, review schema, path signal fraction, and path contrast in every production cache row.

## Validation And Quality Gates

- Use mouse-pair held-out folds for detector development. Do not present marker-guided corridors as unknown-image validation.
- Treat dendrites as nested within mice. Use mouse-level summaries or mixed-effects models for biological inference; do not treat every dendrite as an independent animal.
- Validate automatic backbone proposal, selection, count, length, and density end to end.
- Report key-level MAPE/bias and mouse-level condition trends by region.
- Require direction agreement for the primary density trend before production export.
- For the Module-1 image selector, require grouped holdout `AUC >= 0.75`, balanced accuracy `>= 0.70`, accepted-path recall `>= 0.70`, and explicit-reject specificity `>= 0.60`. Validation must include rejected examples from more than one mouse/batch. Otherwise write `productionReady=false` and force suggestions to `enabled=false`.
- Treat automatic suggestion accept/reject decisions as active-learning labels. Retraining must split by mouse or acquisition batch so near-duplicate images never cross train/validation boundaries.
- For reviewed-spine learning, require nested acquisition-family validation: disjoint training, calibration, and test families in every outer fold. Never select an action threshold on the outer test fold.
- Treat retention, addition, and localization as separate actions. A failed action remains disabled even when another action improves aggregate F1.
- Require cache checks for label ownership, duplicate labels, threshold, NMS radius, model signature, formula consistency, and correction factor.
- Require the current complete neuron-review signature in every cache row. Old automatic-only caches are invalid.
- Use atomic cache and workbook writes.
- Refuse `output_xlsx == manual_input_xlsx`.
- Generate sampled path/spine overlays and retain reviewed ROI provenance.

## Current v3.1 Safety Status

- The bundled raw and shaft-aware checkpoints are research/QC proposal models, not autonomous production models.
- Both checkpoints remain `production_ready=false`; automatic spine deletion, addition, movement, unattended dendrite acceptance, and model-only workbook export are disabled.
- All final spine points must come from the blinded point-review state. The generic exporter accepts completed `edited` or explicitly `accepted` reviews only.
- The aggregate reviewed-model validation is documented in `references/model-card.md`. Those metrics describe historical grouped validation and do not establish performance on a new microscope, stain, brain region, or acquisition batch.
- The bundled CA1/CA3/DG spatial prior contains only aggregate normalized polygons. It is a low-confidence starting proposal and never bypasses ROI review. Ect, PRh, unfamiliar orientations, and unsupported region combinations require manual correction.
- The density correction factor is fixed at `1.0`. No shock/unshock, region-specific, or dataset-specific numerical scaling is permitted.
- Promotion to automatic actions requires a frozen independent unknown-acquisition evaluation satisfying `scripts/runtime/action_gate_spec.json`. Until then, use the model only to reduce search effort inside the mandatory review interface.
- No raw microscopy images, brain atlas PDF, manual workbook, review-state JSON, private map, training cache, or animal-level metadata are distributed with this skill.

## References

- Read `references/v3-parameter-policy.md` before changing thresholds, geometry gates, or model candidates.
- Read `references/v3-output-contract.md` before writing caches, QC, or Excel.
- Read `references/v3-unknown-dataset-module1.md` before onboarding a new 60x dataset or adding a brain region.
- Read `references/model-card.md` before using either bundled checkpoint or evaluating automatic-action promotion.
