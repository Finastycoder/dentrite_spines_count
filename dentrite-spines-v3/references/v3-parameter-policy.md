# V3 Parameter Policy

## Current QC Candidate-Generator Defaults

These values describe the frozen TinySpineCNN baseline used to place points in the
Module-2 human-review pilot. They are not production defaults until independent,
path-matched validation passes.

| Parameter | Value |
| --- | ---: |
| physical calibration | read per OIR; current reference batch is `4.8272 px/um` |
| patch size | `33 px` |
| fine/coarse response sigma | `0.7 / 2.5 px` |
| response peak window | `3 px` |
| path corridor half-width | `3.75 um` |
| NMS radius | `6.5 px` |
| Cycle CNN threshold | `0.450` (QC candidate generation only) |
| single-field CNN threshold | `0.650` (QC candidate generation only) |
| count/density correction | `1.0` |
| Cycle path length | `15-60 um` |
| single-field path length | `15-100 um` |
| fragment bridge gap | `<=10 um` |
| merge tangent cosine | `>=0.45` |
| merge straightness | `>=0.70` |
| Cycle geometric proposal cap | `60` |
| Cycle CNN proposal cap | `30` |
| response candidates per path | `1000` |
| Cycle ROI inward safety margin | `8 um` |
| single-field image-edge safety margin | `8 um` |
| minimum full-resolution path signal fraction | `0.35` |
| minimum full-resolution path contrast | `0.015` |
| review candidates per key | `requested labels + 5`, capped at `20` |
| human-guide search half-width | `5 um` |
| human-guide resampling step | `0.75 um` |
| freehand-guide regularization scale | `1.5 um` |
| refined-centerline smoothing scale | `1.0 um` |
| normal-offset DP transition coefficient | `0.025 * delta_px^2` |
| minimum freehand guide length | `8 um` |
| freehand guides per key | no biological cap; `200` state-size safety guard |

## Automatic Backbone Defaults

Full-resolution baseline:

| Parameter | Value |
| --- | ---: |
| Frangi sigmas | `(1, 2, 3)` |
| vesselness percentile | `92` |
| high-pass background sigma | `16.7 px` |
| high-pass percentile | `99.5` |
| Otsu factor | `0.50` |
| minimum object | `50 px` |
| twig pruning | `2.5 um` |
| maximum median radius | `2.5 um` |
| maximum p90 radius | `3.5 um` |
| maximum radius CV | `0.75` |
| minimum straightness | `0.20` |
| maximum component excess | `0.42` |
| maximum corridor foreground | `0.72` |
| minimum enhanced mean | `0.05` |

For downsampled Cycle proposals, divide `px_per_um` and background sigma by the factor. Use Frangi `(1,2)` at factor 2, `(0.8,1.3,2.0)` at factor 3, and `(0.7,1.2,1.8)` at factor 4.

## Threshold Policy

- Store both directions of calibration explicitly. For the 2025-08-30 60x OIR batch, `0.2071601898 um/px = 4.8271823 px/um`; use `length_um = length_px * um_per_px = length_px / px_per_um`. Never label `4.8272` as `um/px`.
- Normalize BFIO physical units to micrometers and preserve the source unit. Do not copy the first image's scale across a batch unless equality has been audited.
- Prefer one fixed threshold across acquisition modes for the replacement path-aware model.
- Separate acquisition-mode thresholds require prespecified, mouse-held-out evidence that one threshold cannot maintain calibration; never infer thresholds from the biological comparison being tested.
- The historical `0.450/0.650` split is allowed only to reproduce the current QC pilot and must not be promoted as a production rule.
- Thresholds must not differ by condition, mouse, or CA1/CA3/DG/Ect/PRh.
- Tune on held-out mice or a prespecified stratified final-model calibration set.
- Optimize raw count/length/density and visual plausibility. Never fit a downstream count/density multiplier.
- Numeric path gates remove obvious artifacts only. They never replace human neuron acceptance.
- Recalibrate thresholds for a materially different microscope, objective, staining, bit depth, or pixel calibration.

## Module-2 Blinded Review Pilot

- Freeze the Module-1 candidate set and aggregate cache before generating points.
- Use exactly 90 dendrites for the first calibration pilot when the current dataset is available:
  - all 30 single-field dendrites;
  - all 30 mouse-626 Cycle dendrites;
  - 30 other Cycle dendrites, two from each `5 mice x 3 regions` stratum.
- Keep condition, mouse, region, source path, model score, threshold margin, risk tag, and sampling stratum out of the public manifest and UI.
- Store those fields only in a private map that the HTTP server refuses to serve as a static asset.
- Randomize the public order deterministically from the frozen review SHA, model SHA, and pilot version.
- Require every regenerated count to equal the frozen cache count before opening the panel.
- Preserve raw AI points. Store remove/move/add operations separately and derive reviewed points without overwriting the raw list.
- Treat `route_to_module1` as no measurement, not a zero count.

## Replacement Detector Requirements

- Use path-aligned, multiscale inputs that include raw/global intensity, local contrast, shaft mask, centerline distance, tangent/normal coordinates, and wider context.
- Require evidence of shaft-neck-head attachment instead of accepting any local maximum inside a wide corridor.
- Assign each point exclusively to one reviewed centerline.
- Replace fixed isotropic NMS with side-aware, arc-length/head-size suppression; keep the raw unsuppressed candidates for audit.
- Estimate uncertainty from mouse-held-out ensembles or perturbation stability and use it only for hidden sampling, never as a visible reviewer cue.
- Split training/validation by whole mouse or acquisition batch. Near-duplicate Cycle images must never cross folds.
- Fix the threshold before final held-out evaluation. Do not optimize on Shocked/Unshocked direction or region means.

## Final90 Reviewed-Truth Learning Defaults

These settings encode the completed 90-dendrite review. They define a research/QC learning head, not a production detector.

| Parameter | Value |
| --- | ---: |
| frozen reviewed dendrites / final heads | `90 / 2599` |
| multiscale DoG candidate pairs | `(0.45,1.4)`, `(0.7,2.5)`, `(1.1,4.0) px` |
| path corridor half-width | `18 px` |
| cross-scale candidate deduplication | `1.5 px` |
| positive match radius | `5 px`, one-to-one |
| negative exclusion radius | `7 px` |
| raw-proposal lineage radius | `2.25 px` |
| localization ambiguity radius | `10 px` |
| maximum predicted offset | `6 px` |
| random-negative ratio | `3` per positive after hard negatives |
| oriented patch | `65 x 65`, four channels |
| structured deduplication | same dendrite + same side + head `<=1.5 px` + arc `<=1.5 px` |
| outer validation | `5` acquisition-family folds |
| operating threshold selection | disjoint inner acquisition-family calibration fold |
| minimum 5-px F1 gain | `0.02` absolute over frozen raw baseline |
| density correction | `1.0` |

- The four channels are source-normalized inverted intensity, multiscale DoG, shaft mask, and signed shaft distance. Rotate each patch into local tangent/outward-normal coordinates before inference.
- Initialize the reviewed head randomly. Never load the historical TinySpineCNN encoder or score into this learner.
- Existing-point retention, new-candidate addition, and tangent/normal localization are separate actions with separate gates. Explicitly removed raw points are hard negatives; additions are positive image locations, not a count quota.
- Group same-source dendrites and same-mouse/same-slice Cycle region copies into one acquisition family. A family may appear in only one of training, calibration, or test within an outer fold.
- Keep opposite shaft sides distinct during duplicate suppression. The completed truth contains legitimate closely spaced heads that the historical fixed `6.5 px` circular NMS would merge.
- The final90 calibration selected median retention `0.3123`, addition `1.10` (sentinel meaning disabled), same-side head/arc deduplication `1.5/1.5 px`, and localization disabled. These values are reproducibility metadata, not production authorization.
- Because the assistant failed the `0.02` F1-gain and absolute count-bias gates, all automatic actions remain disabled. Use its scores only for blinded review ordering until an independent unknown-image set passes every gate.

## Module-2 Human-Review Triage Defaults

| Parameter | Value |
| --- | ---: |
| TTA variants | identity, contrast `0.9/1.1`, normal-axis shift `-1/+1 px` |
| point-queue removal-recall target | `0.80` on disjoint calibration families |
| learned quick-tier minimum nested OOF AUC | `0.65` |
| quick-tier maximum major-count-error rate | `0.15` |
| focused-to-full blinded audit promotion | `0.15` |
| review workload weights | quick `0.15`, focused `0.55`, full `1.0` |
| automatic point deletion | disabled |
| automatic addition cues | disabled |
| automatic coordinate movement | disabled |

- Define a major count error as `abs(raw_count - reviewed_count) > max(2, ceil(0.10 * reviewed_count))`. Use it only as the blinded risk-model validation label, never as a detector input or target count.
- Risk features may include mapped-candidate fraction, retention-boundary fraction, TTA crossings/dispersion, predicted-offset dispersion, shaft contrast, Laplacian focus, and saturation. They may not include acquisition mode, mouse, condition, region, count, density, source path, folder, or absolute coordinates.
- Select risk-model thresholds inside a disjoint acquisition-family calibration fold and evaluate once on the corresponding outer test families. An AUC below `0.65`, an empty quick tier, or quick-tier major-error rate above `0.15` disables learned low-risk routing.
- The current final90 risk rank failed (`AUC 0.3477`), so quick routing is disabled. Do not invert the score, tune it to final counts, or relabel high/low to make the table look favorable.
- In fail-closed mode, route hard image/path outliers to full review and all others to focused review. Focused means a complete image scan with likely false-positive raw points emphasized; it does not permit reviewing only the highlighted locations.
- Calibrate the deletion-priority queue on disjoint families. Current OOF performance queues `53.49%` of raw points and captures `84.22%` of manually removed points. Unqueued points remain visible and editable.
- Disable addition cues when grouped evidence is inadequate. The reviewer must search the full dendrite for missing spines. Never expose a large low-precision candidate cloud merely to claim high recall.
- If the triage sidecar is absent, stale, unsigned, malformed, or enables automatic actions, the server must assign full review to every manifest item.

## Partial-Pilot Active-Learning Defaults

These settings create conservative pre-corrections for continued human review. They are not production detector defaults.

| Parameter | Value |
| --- | ---: |
| candidate DoG scales | `(0.45,1.4)`, `(0.7,2.5)`, `(1.1,4.0) px` |
| candidate peak window | `3 px` |
| cross-scale deduplication | `1.5 px` |
| path corridor half-width | `18 px` |
| truth matching radius | `5 px` |
| negative exclusion band | `<=7 px` from truth |
| addition suggestion NMS | `4 px` |
| existing-point logistic L2 | `10` |
| candidate logistic L2 | `20` |
| provisional deletion probability | `>=0.75` |
| addition precision gate | `>=0.90` with at least two held-out true positives |
| automatic movement | disabled |

- Use exactly five compact features: score margin/raw CNN score, centerline distance, DoG z-score, bridge-versus-ring contrast, and Hessian blobness.
- Standardize inside each training fold only. Use unweighted logistic loss, no intercept penalty, and group entire `sourceFile` values together.
- Acquisition threshold may be subtracted from existing raw-point scores only to normalize the historical QC generator (`0.65` single field, `0.45` Cycle). It is not a biological group input and is not used for candidate CNN score.
- Select or disable each action class independently. A deletion gate does not validate additions; neither validates coordinate movement.
- Apply proposals only to `pending` records with a matching manifest and base-state SHA256. Preserve completed records exactly and keep targets pending.
- Treat all partial-pilot models and edits as manual-review aids with `productionReady=false`.

## Candidate Caps

- Caps control runtime and memory, not reported values.
- The top-1000 response cap retained about 97.9% of training positives.
- Present up to five alternatives beyond the requested label count for human review; leave labels blank when too few candidates are accepted.
- If QC shows a target path consistently ranks below the cap, raise the cap and revalidate runtime and trends.

The candidate caps above apply only to historical automatic-backbone validation. Production Module 1 does not preselect whole-image candidates. Its path set is defined by human freehand guides and is not capped by the workbook's 5/10 template slots. The 200-guide guard is only malformed-state protection.

`v3-guided-ridge-dp-2` uses the guide only to define a narrow search corridor. It regularizes high-frequency mouse jitter before image-ridge snapping and applies a smaller physical-scale smoothing pass after snapping. Existing manually confirmed `v3-guided-ridge-dp-1` candidates remain valid by their own candidate signatures; redrawing or re-refining a guide replaces that candidate with `dp-2`.

## Validation Boundaries

- Colored markers are validation truth only.
- Marker-guided crops or corridors cannot establish unknown-image end-to-end performance.
- OOF threshold and final all-data-model threshold are separate calibration surfaces.
- Report both broad production error and the stratified threshold-calibration error; do not substitute the smaller calibration-subset error for production performance.

## Prohibited Legacy Behavior

- Do not use `2.348`, Shocked/Unshocked-specific factors, region factors, or any other output multiplier.
- Do not use the old v2 prominence/scale workflow as production v3.
- Do not silently reuse unsigned caches after the model or thresholds change.
- Do not reuse automatic-only caches that lack candidate ID and review-state signatures.
