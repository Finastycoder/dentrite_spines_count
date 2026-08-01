# V3 Output Contract

## Excel

- Preserve sheet names, merged cells, styles, labels, and all values outside measurement blocks.
- Clear measurement cells only in the generated auto workbook.
- Write raw spine count to the adjacent count column, raw length in micrometers to the length column, and `=count/length*1000` to the density column.
- Historical template slots do not cap selected dendrites. Write overflow measurements to an `All_Guided_Dendrites` sheet and include them in QC/statistical outputs.
- Leave intermediate columns blank.
- Refuse to overwrite the manual input workbook, even when explicitly passed as the output path.
- Write to a temporary workbook and atomically replace only the named auto workbook.

## No Output Scaling

- `correction_factor` must equal `1.0`.
- `calibrated_spines == raw_spines` and `calibrated_density_excel == raw_density_excel` are compatibility aliases only.
- Any non-unit factor is a hard export error.

## Per-Key Cache

- Write each key atomically.
- Cache labels must be unique and belong to that `(folder, region)` key.
- Record mode threshold, NMS radius, model SHA256, and cache schema version.
- Reuse only caches whose signature matches the current model and schema.
- Verify `density_excel == spines / length_um * 1000` before assembly.
- Record `neuron_candidate_id`, `neuron_review_decision`, `neuron_review_state_sha256`, and `neuron_review_schema_version`.
- Every exported row must map to a human-guided refined candidate in `selectedCandidateIds` for a confirmed region in the current complete review state.

## Neuron Review

- Guided image manifest must record every matched source image, analysis bounds, display/original coordinate transform, and a stable manifest SHA256.
- Candidate review must not contain or display spine counts. Spine CNN inference starts only after acceptance.
- Review state stores one entry per `(folder, region)` key with `guideStrokes`, `refinedCandidates`, `selectedCandidateIds`, and `confirmed`.
- Each freehand guide records original-pixel points, source image, overview index, and stable guide ID. Each refined candidate records its guide ID and refinement algorithm version.
- Candidates in a confirmed region's selected set are accepted for Module 2. Unselected refined candidates are `not_needed`.
- Bind the review state to the complete guided image-manifest SHA256.
- Module 2 must fail closed while any guide is unrefined, any region is unconfirmed, the image manifest changes, or a candidate has an unknown/invalid refinement signature. Individually confirmed `dp-1` candidates and new `dp-2` candidates may coexist because each candidate ID is validated against its recorded algorithm version. A spine-model change invalidates measurement caches, not neuron decisions.
- Preserve timestamped review-state history and write the latest state atomically.

## Spine Review

- Bind the public review manifest to the frozen neuron-review SHA256, model SHA256, pilot version, and density definition.
- The public manifest may contain only blinded item ID, image asset, dimensions, centerline, raw point IDs/coordinates, raw count, length, and raw density.
- Keep condition, mouse, brain region, source file, model score, threshold, risk labels, and sampling stratum in a server-private map. Reject static HTTP access to that map and to review-state history.
- Store review state as edits against immutable raw points: `removedPointIds`, `movedPoints`, `addedPoints`, status, note, and timestamp.
- Valid statuses are `pending`, `accepted`, `edited`, and `route_to_module1`.
- A review with edits cannot be serialized as `accepted`; normalize it to `edited`.
- Record raw and reviewed counts/densities separately. Never replace raw model output with the reviewed value.
- Export active-learning point labels only after signature validation. Manual additions are positive points; removals are negative labels for the original AI candidates.
- Do not write pilot-reviewed values into the production workbook. First use them for path-aware model development and independent validation.

## Active-Learning Pre-Corrections

- Bind every proposal to the public-manifest SHA256 and the exact base review-state SHA256.
- Record training blind IDs, algorithm version, action thresholds, grouped held-out metrics, and `productionReady=false`.
- A merge may update only `removedPointIds`, `movedPoints`, and `addedPoints` for items that were `pending` in the base state. Preserve status as `pending`, preserve notes/timestamps unless the reviewer changes them, and never alter completed/training items.
- Validate raw point IDs, added-point IDs, image bounds, duplicate IDs, training-item count, and manifest integrity before writing.
- Dry-run first. On apply, create a timestamped byte-for-byte backup, recheck the state hash immediately before replacement, and write atomically.
- If an action class fails its grouped precision gate, serialize no proposals for that action. Do not replace a failed addition model with a lower threshold, count factor, or condition-specific rule.
- Pre-corrected values are not reviewed measurements. Workbook export remains blocked until the corresponding items are explicitly confirmed by a human.

## Reviewed-Truth Model Artifacts

- Canonical truth must record the frozen state, public manifest, private map, Module-1 review signature, every source asset content hash, and the deterministic final-point derivation. Abort on any mismatch.
- Keep the candidate dataset, feature-map manifest, oriented-patch manifest, fold checkpoints, nested OOF predictions, item prediction CSV, validation JSON, QC image, final checkpoint, and final sidecar as separate signed artifacts.
- The validation JSON must record candidate coverage by acquisition mode, every outer family split, inner-selected operating settings, point metrics at `3/5/6.5 px`, count and density error, source macro metrics, localization error, family bootstrap interval, forbidden inputs, production blockers, and every acceptance check.
- The final sidecar must include `truthStateSha256`, dataset/checkpoint/report/cache hashes, algorithm/schema versions, model inputs, candidate generator, retention/addition/localization settings, structured deduplication distances, `densityCorrectionFactor=1.0`, `endToEndLeakFree`, `humanReviewRequired`, `automaticActionsEnabled`, `automaticActionPolicy`, and `production_ready`.
- An addition threshold above `1.0` is a serialized disabled sentinel, not a probability threshold. Emit no automatic additions in this state.
- When `acceptedForV3ResearchAssistant=false`, model scores may only prioritize candidates in the blinded spine-review UI. They may not pre-delete, add, move, finalize, or export points automatically.
- When `production_ready=false`, retain raw proposal counts, model-assisted predictions, and human-reviewed counts as distinct fields. Only explicitly reviewed final points may be used for research QC summaries; model-only values remain barred from the production workbook.

## Review-Triage Sidecar

- Keep the public triage sidecar separate from the immutable raw manifest and review state. Bind it to `manifestSha256`, algorithm version, and its own canonical `triageSha256`.
- Public per-item fields are limited to `blindId`, `reviewMode`, `uncertainPointIds`, and optional validated `additionCues`. Do not expose risk probability, model score, threshold, condition, mouse, region, acquisition mode, source file, count error, density, or audit-promotion status.
- Required public policy fields include `automaticActionsEnabled=false`, `humanActionRequiredForEveryDendrite=true`, `quickTierEnabled`, `learnedRiskRoutingEnabled`, `additionCuesEnabled`, `focusedModeRequiresWholeImageScan=true`, and the blinded audit fraction.
- Store numerical risk features, OOF probabilities, fold definitions, calibration thresholds, human error labels, audit-promotion flags, failed model evidence, and workload metrics only in the private reviewed-model directory. The HTTP server must not expose this file as a static asset.
- Validate that every manifest item appears exactly once, every uncertain point ID belongs to that item's immutable raw points, every cue is in bounds, no automatic action is enabled, and the canonical triage hash matches before serving the sidecar.
- Missing or invalid triage data must produce an in-memory fallback assigning every item to `full`, queuing every raw point, providing no addition cues, and preserving the existing review state unchanged.
- Focused review may dim stable rings and navigate among disputed points, but all points and the complete dendrite image must remain visible. A point queue changes display priority only; it never writes `removedPointIds`, `movedPoints`, or `addedPoints`.
- Triage regeneration must not reset completed reviews, alter timestamps, overwrite a frozen reviewed-truth snapshot, or change the workbook. Review-state writes remain atomic and history-backed through the existing server.

## QC CSV Required Fields

- `label`, `folder`, `region`, `source_file`
- `roi_source_json`, `roi_fraction`, `review_status`
- `status`, `coverage_status`, `candidate_note`
- `raw_spines`, `length_um`, `raw_density_excel`
- `correction_factor`, `calibrated_spines`, `calibrated_density_excel`
- `quality_score`, `model_confidence`, `selection_score`
- `segment_index`, `tile_y`, `tile_x`
- `mode`, `score_threshold`, `nms_radius_px`
- `model_path`, `model_sha256`, `cache_schema_version`
- `neuron_candidate_id`, `neuron_review_decision`
- `neuron_review_state_sha256`, `neuron_review_schema_version`
- `path_signal_fraction`, `path_contrast`

Use explicit `unfilled` rows and reasons when accepted candidates are fewer than labels.

## Pre-Export Gates

- Every key cache exists.
- Every key meets the prespecified minimum accepted-dendrite count.
- Every region is confirmed and every exported candidate belongs to that region's selected set.
- No duplicate or foreign labels.
- Threshold and correction factor match the acquisition mode policy.
- Density formula is numerically consistent.
- Original manual workbook hash is recorded before and unchanged after export.
- Mouse-level primary density trends are reported when manual validation exists.
- Checkpoint and sidecar metadata agree on model SHA256, patch size, NMS, density correction, and `production_ready`.
- A checkpoint marked `production_ready=false` may be loaded only with an explicit QC/manual-review override and may not drive production workbook export.
- The replacement detector passes path-matched, mouse-held-out point/count/length/density validation without condition-, mouse-, or region-specific thresholds and without a density multiplier.
- Report dendrites nested within mice using mouse-level summaries or a mixed-effects model; point-level GraphPad tests cannot treat dendrites as independent animals.
