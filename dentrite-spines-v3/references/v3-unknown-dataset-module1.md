# V3 Unknown-Dataset Module 1

## Purpose

Use this contract when a new Golgi dataset has not participated in detector training. Module 1 prepares reviewed brain-region ROIs and raw-image panel decisions only. It must finish before neuron selection or spine counting begins.

## Current Reference Implementation

- Project runtime: `scripts/runtime/`, copied into a user-selected project directory by `scripts/init_project.py`
- Builder: `build_roi_manifest.py`
- Reviewed multiregion prior builder: `build_multiregion_prior.py`
- Review page/server: `roi_review.html`, `roi_review_server.py`
- Reviewed-ROI image-content learner: `learn_single_region_roi_model.py`
- Pending learned proposals: `pending_proposals_v2.json`
- Manual-first neuron review builder: `build_neuron_review_v3.py`
- Neuron review page/server: `neuron_review/neuron_review.html`, `neuron_review/neuron_review_server.py`
- Image-driven guide refinement: `guided_neuron_refinement_v3.py`
- Repeated-focus neuron identity audit: `audit_duplicate_neurons_v3.py`
- Launcher: `scripts/dentrite_spines.py`
- Installation check: `scripts/doctor.py`

Reuse the interaction and state contract. Every project path comes from `project_config.json`.

## Inventory And Provenance

1. Include eligible 60x Cycle mosaics and single-field folders when the request is 60x-only.
2. Read raw OIR before TIFF. When no OIR exists, unmarked TIFF is a supported raw input; historical marked TIFF is audit-only and must not train production features.
3. Create one review item per selected raw source. Do not silently discard additional OIR/focus panels in a folder.
4. Detect near duplicates within an acquisition folder. Recommend the sharper item, but let the reviewer include either or both.
5. Preserve source SHA256, dimensions, BFIO physical size and source unit, preview mapping, atlas SHA256, proposal method, and review UI version.

## Scale Contract

Read calibration per OIR and normalize it to micrometers:

`length_um = length_px * um_per_pixel = length_px / pixels_per_um`

The 2025-08-30 batch is uniformly `0.207160189800746 um/px`, whose reciprocal is `4.8271822929 px/um`. The reciprocal is not `um/px`. If units are nm or mm, convert before storing; reject unknown units.

## ROI Proposal Modes

### Single Region

When a folder contains exactly one of CA1, CA3, DG, Ect, or PRh, use the folder label as the intended region and trace the valid acquisition/mosaic footprint. A full rectangular footprint is valid when the whole image was acquired; preserve irregular black mosaic gaps when present. Focus or contrast may prioritize review but must not shrink the region to one sharp patch.

After enough confirmed single-region ROIs exist, a pending-only image-content learner may reduce redraw work:

1. Freeze and hash every latest confirmed or excluded state. Never train into, rewrite, or auto-confirm those files.
2. Learn only from raw grayscale content features such as robust intensity, multiscale local mean/variance, gradient, Laplacian, and dark-detail response. Do not input mouse, condition, region label, folder name, source path, density, or absolute/normalized pixel coordinates.
3. Split validation by complete acquisition folder so sibling OIR panels stay together. Set a prespecified grouped IoU gate before applying the model.
4. Apply the validated model only to items without server state. Write proposals to a separate sidecar with the model/checkpoint hash, validation metrics, locked-state hashes, per-item area, and QC flags.
5. Keep `productionReady=false`, `humanReviewRequired=true`, and proposal confidence low. Region labels may route a proposal to the correct UI color/slot only; they are not model features.
6. When Ect/PRh have no reviewed training masks, flag every Ect/PRh proposal accordingly. Treat the output as tissue-footprint assistance, not atlas-level Ect/PRh boundary proof.
7. Smooth only small texture-scale notches. Preserve large concavities and acquisition gaps; reject empty, tiny, or near-full-frame failures for manual redraw.

### CA1/CA3/DG Multiregion

The bundled prior is built from deduplicated reviewed original-pixel polygons. Only aggregate normalized polygons and validation summaries are distributed; source paths, ROI states, and microscopy images are excluded:

| Region | Reviewed masks | Independent masks | Mean LOO IoU | Minimum LOO IoU |
| --- | ---: | ---: | ---: | ---: |
| CA1 | 5 | 4 | 0.639 | 0.505 |
| CA3 | 5 | 4 | 0.442 | 0.362 |
| DG | 4 | 4 | 0.535 | 0.410 |

Rasterize normalized masks, deduplicate identical truth, average per region, assign each pixel to the highest-probability region above 0.5, leave a narrow unassigned boundary gap, intersect with the current acquisition footprint, and extract one irregular polygon per expected region. This produces zero-overlap starting proposals but remains low confidence because there is no image registration or U-Net segmentation.

### Ect And PRh

Use the supplied mouse atlas, coronal pages approximately 92-124. Ect is generally dorsal to PRh; PRh is generally dorsal/lateral to LEnt. In a preselected single-region 60x field, use the acquisition footprint and require correction. Do not claim that a local texture mask anatomically separated Ect from PRh. A future Ect/PRh multiregion image needs new reviewed training polygons or manual-first ROIs.

## Review UI And State

- Fixed independently scrollable item list; readable desktop controls.
- Fit/1x/1.5x/2x/3x zoom, mouse-centered magnifier, closed freehand lasso drawing with the left button, and panning with the right button.
- Draw the complete irregular boundary and return near the start point. Show an open dashed stroke while drawing, a visible start marker, and a closure cue; an unclosed stroke must not replace the current ROI.
- Transparent region colors that do not hide microscopy signal.
- Include/exclude decision with reason; no maximum item or region count.
- Local draft autosave and server state/history. A local draft made after an earlier confirmation takes precedence until it is saved or discarded.
- Save locks navigation and drawing. A response updates only the captured request image ID, then advances to the next pending item.
- Server validates expected-region polygons, unique points, bounds, and area; it strips unexpected region fields. Canonicalize a submitted lasso through a bounded raster mask, retain the largest component, and extract a smoothed external contour. Record whether a mild self-intersection was repaired instead of rejecting it outright. Reject only geometry that still collapses or remains implausible.
- State/history writes are serialized and atomic with unique temporary names. Static URLs cannot expose saved review JSON.
- Loading priority is local draft, then confirmed server state, then learned sidecar proposal, then the manifest fallback. Restoring the automatic ROI uses the learned proposal when one exists. Learning and restore actions never auto-confirm an item.

## Module 2 Gate

After ROI completion, build one neuron-review key per `imageId + region`; never collapse sibling OIR panels into a folder-region key. Bind every overview to source SHA256, ROI-state SHA256, ROI-state-set SHA256, and per-OIR calibration.

When no automatic image selector has passed grouped unknown-batch validation, keep suggestions disabled and start from human freehand guides. Smooth hand tremor and snap only inside a narrow local corridor using `v3-guided-ridge-dp-2`. Keep the locked 3x detail review, blue/orange decisions, no maximum selected count, and a prespecified minimum retained count. Generate region filters from the manifest so Ect and PRh are not dropped.

Module 2 remains blocked until every included OIR has a confirmed ROI, every excluded OIR has an explicit reason, every neuron-review key is confirmed, every guide has a supported refined path, and the minimum retained-path rule passes. Hash both completed states and bind subsequent spine caches to them. A changed ROI, image set, calibration, guide, or selected path invalidates downstream measurement caches.

### Repeated Fields And Focus Levels

When multiple OIR panels show the same field at repeated focus levels, do not count every reviewed path independently:

1. Keep the human neuron-review state immutable. Register all user-declared repeated panels with raw-image feature matching and robust geometric estimation.
2. Transform retained centerlines to a shared coordinate system. Compare local path overlap, median and tail distance, orientation, containment, length coverage, and image focus. Filename similarity alone is not evidence of duplicate identity.
3. Automatically exclude only a cross-panel pair that passes registration plus either strict overlap, small focus-jitter overlap, endpoint-only tracing variation, or clear contained-segment identity. Never deduplicate two paths from the same panel in this stage.
4. Retain one sharper representative per verified identity cluster. Keep uncertain pairs included until visual QC or manual review resolves them; do not silently delete them.
5. Write a separate signed `unique_neuron_selection.json` sidecar containing the manifest hash, neuron-review-state hash, registrations, identity edges, representatives, included IDs, excluded duplicate IDs, and reproducible selection hash.
6. Module 2 must iterate `includedCandidateIds` from this sidecar, keyed by `imageId + region`. Bind all measurements and exports to the unique-selection hash in addition to ROI and neuron-review hashes.

### Unknown-Batch Spine Review

Use `prepare_spine_review_v3.py` in the current reference project to generate raw point proposals only after the unique-neuron sidecar passes. Partition work by complete source-image group so each OIR is loaded once, write signed resumable shards, and assemble only when the shard candidate-ID union exactly equals `includedCandidateIds`.

The public spine-review manifest must remain blinded: expose only a blind ID, local image, centerline, raw point coordinates, length, and density. Keep candidate ID, image ID, mouse, condition, region, source path, model score, and risk evidence in the server-only private map. Static HTTP must deny the private map and review state.

For a checkpoint with `production_ready=false`, all raw points are review proposals. Permit whole-dendrite acceptance to reduce clicks when the proposal is correct, but retain point deletion/restoration, addition, movement, undo, notes, and `route_to_module1`. Do not export final workbook measurements until every unique dendrite has a completed review decision and every routed centerline is resolved.
