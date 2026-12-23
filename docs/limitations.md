# Technical limitations

## Input

- **T2 only.** The networks and the calibration are for T2-weighted MRI.
- **Slices thicker than 3 mm** give poor maps.
- **Evaluated on BraTS scans**, which are skull-stripped and registered already. The route from a raw scan (brain extraction and
  registration) was tested on few scans.
- **The input checks do not see everything**: a left-right mirrored scan passes, and a wrong contrast only gives a note. See
  [input data](input-data.md#what-the-checks-cannot-see).

## Maps and answers

- **Coverage differs.** UCCD and cDDPM use the central 100 slices, SCRD4AD the central 60 %, MAD-AD the middle 70 %. Elsewhere the map
  is 0 and the slice is `not analysed`.
- **Small lesions are often missed**, and normal tissue or artefacts can be segmented.
- **Thresholds shift with the scanner.** They hold the budget on the validation scans of BraTS 2020; on other data the
  false-positive volume can be higher or lower. The answers per slice and per volume shift with them.
- **A scan without a lesion can be called `true`.** On the built-in scan of a healthy volunteer (IXI), UCCD, cDDPM and IterMask3D segment
  72, 77 and 24 cm3 at the default threshold, the other six methods less than 12 cm3. UCCD and cDDPM are scaled within each scan, so
  every scan has high values. For an answer per volume, set `--min-volume` on scans of your own.
- **The calibration tissue** comes from scans with tumours (voxels more than 10 mm from any label), not from healthy volunteers.
- **IterMask3D is scaled by a fixed constant**, unlike in the study ([methods](methods.md#itermask3d-itermask3d)).
- **IterMask3D can be unstable.** On some scans another noise seed, or a tiny change of the scan, gives a clearly different map. The
  code of its authors does the same. The fixed seed repeats one of the possible maps.
- **CPU and GPU draw different random numbers.** The maps of UCCD, cDDPM, MAD-AD, IterMask3D and StRegA can differ between them.

## Evaluation

- The tests in the paper are exploratory. See [hypotheses](hypotheses.md#status-of-the-evidence).
