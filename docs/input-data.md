# Input data and preprocessing

## What scans fit

| Needed | Detail |
| --- | --- |
| Contrast | T2-weighted MRI. Not T1, FLAIR or CT |
| Coverage | The whole head: at least 80 mm and 10 voxels in each direction |
| Format | NIfTI (`.nii`, `.nii.gz`), or a folder with exactly one DICOM series |
| Dimensions | One 3-D volume |
| Slices | 3 mm or thinner. Thicker slices do poorly |

A folder given with `--input` may hold one NIfTI file or one DICOM series. For DICOM, give the folder, not a single file. With
`--input-folder`, each NIfTI file and each subfolder counts as one scan.

## What happens to a raw scan

This is also the route for a scan that is skull-stripped but not in SRI24 space. In a test with five scans the brain came
out 3 to 8 % larger, and no more than 0.04 cm3 of tumour was cut away (two of the scans had a tumour).

1. **Reading.** DICOM is converted with `dcm2niix`. Missing values are set to 0.
2. **Brain extraction.** HD-BET finds the brain on the original T2.
3. **Registration.** FSL `flirt` moves the skull-stripped scan onto the SRI24 atlas (12 degrees of freedom, correlation ratio).
   The search is limited to 30 degrees.
4. **Checks**, listed below.
5. After the method has run, the map is moved back to your original scan with the inverse of the same registration.

StRegA also needs a tissue map (FSL `fast`), which takes a few minutes per scan.

## Checks that stop a scan

The scan is not analysed. `NOT_ANALYSED.txt` says why, and `preprocessing/` holds the prepared images so that you can look.

| Check | Limit |
| --- | --- |
| Brain volume | 800 to 2200 cm3 |
| Overlap of the brain with the atlas brain (Dice, 0 to 1) | at least 0.85 |
| The brain fits the atlas better turned front to back, upside down, or both | must not happen |
| Change of volume by the registration | factor 0.4 to 2.0 |

`--force` runs the methods anyway and writes the failed check into every result.

## Notes that do not stop a scan

- Voxels larger than 3 mm in any direction.
- Fluid darker than white matter, which is unusual for T2. Check the contrast.
- The route from a raw scan was tested on few scans: look at the pictures.

## What the checks cannot see

- A **left-right mirrored** scan passes: a brain looks much the same mirrored. A wrong header can swap left and right in the result.
- A wrong contrast gives a note at most. A T1 or FLAIR scan may run and give a map with no meaning.
- The CT test only looks for many strongly negative values.
- Small errors of brain extraction or registration can pass all checks.
- The volume limits are those of adult brains. Smaller brains are refused.

Always look at the pictures in the report.

## Prepared scans: `--preprocessed`

Use this for scans that are already skull-stripped and in SRI24 space, as BraTS scans are. Such a scan has 240 x 240 x 155 voxels
of 1 mm, and more than half of the volume is zero. Brain extraction and registration are skipped; FSL is then needed only for
StRegA. The volume and atlas checks still run.

## `mirto preprocess`

Runs steps 1 to 4 only, and writes `<case>/preprocessing`: `t2_sri24.nii.gz`, `brain_sri24.nii.gz` and `preprocessing.json`.
