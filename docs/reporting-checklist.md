# Reporting checklist for unsupervised anomaly segmentation

One page, for authors and reviewers. Names in brackets are the checks in `src/mirto/evaluation/evaluator.py`.

**Gate names.** A *gate* is a pass/fail condition that must hold before a number is reported.
**G1'** registration (below; G1 is an earlier form with a fixed 0.95 overlap rule, which rejects some
correct registrations); **G2** one reference; **G3** disjoint splits; **G4** threshold invariance;
**G5** Dice identity; **G6** one-to-one lesion matching. **D1 to D5** are diagnostics for localisation errors.

## Reference and geometry

- [ ] One reference mask and one canonical grid for all methods; identical file checksum (G2).
- [ ] Registration checked for every method and subject (G1'): (i) centroid of the mapped reference within
      3 mm of the canonical one inside the field of view; (ii-a) the applied transform has the highest
      cohort-mean Dice among 56 candidates (8 in-plane orientations by 7 axial offsets); (ii-b) no
      alternative beats it for the subject by more than 0.02; (iii) Dice at least 0.85.
- [ ] The voxel volume actually used for every cm3 figure stated and checked against the image header.
- [ ] Localisation diagnostics reported: rank stability under an injected fault (D1), cross-method
      correlation (D2), share of subjects with AUROC below 0.5 (D3), best flip or offset minus identity
      (D4); the Jaccard bound between two references holds (D5). A score that does not fall when the map
      is flipped is not localising.

## Splits and thresholds

- [ ] No validation or hold-out subject in any test number (G3).
- [ ] Every threshold, budget and risk level chosen without the test subjects; selection rule and
      tie-break stated.
- [ ] Threshold given with every Dice, sensitivity and false-positive number; realised false-positive
      volume per scan reported as median and 95th percentile.
- [ ] AUROC and AUPRC unchanged by threshold and post-processing (G4): they cannot support a claim about
      delineation.

## Metrics, denominators and ties

- [ ] Subject mean, subject median and pooled values, never interchanged.
- [ ] Dice equals 2 TP / (predicted + reference) within 1e-6 (G5).
- [ ] Lesion definition stated in full (connectivity, size floor, hit criterion); one predicted component
      per lesion and the reverse (G6); sensitivity over above-floor lesions.
- [ ] AUROC with midranks, average precision with tied scores as one threshold (voxels outside the field of
      view set to zero form one large tie group).
- [ ] No marginal slice-level AUROC without an anatomy control (covariate-adjusted AROC and a
      covariate-only scorer).

## Comparisons

- [ ] Paired subject bootstrap, same resamples for every quantity, seed stated; differences with intervals.
- [ ] Declared families and multiplicity correction.
- [ ] Where methods swap order between defensible choices, the lead reported in both directions.
- [ ] A post-processing gain shown not to be threshold relaxation: compare at equal realised
      false-positive volume. Adding a component raises Dice only if its purity exceeds Dice/2.
- [ ] All methods trained on the same healthy data, or the difference stated.

## Risk control and provenance

- [ ] Calibration subjects disjoint from evaluation subjects; finite-sample correction included.
- [ ] Every reported number traceable to the run that produced it; superseded runs removed.
