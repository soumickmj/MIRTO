# Troubleshooting

Find your message below. Messages start with `mirto:` or with the case name.

## Finding files

| Message | Cause and solution |
| --- | --- |
| `... does not exist. Inside a container only bound folders can be seen` | The path is wrong, or the folder is not bound. Add `--bind /your/folder:/data` and write the path below `/data` |
| `... cannot be found here` (menu) | The same. Type the path inside the container |
| `... is not a folder. For one scan use --input, for a folder of scans --input-folder` | Use `--input` for one scan |
| `... holds no NIfTI file and no subfolder` | Wrong folder for `--input-folder` |
| `... holds N NIfTI files: give the T2 file itself` | Name the file |
| `two scans have the same name: leave --keep-names out` | As it says |

## Reading scans

| Message | Cause and solution |
| --- | --- |
| `... is not NIfTI (.nii or .nii.gz); for DICOM give the folder of the series, not one file` | Give the folder |
| `... cannot be read as NIfTI: ...` | The file is damaged or is not NIfTI |
| `dcm2niix is not installed: convert the DICOM series to NIfTI first` | Python installation without `.[models]` |
| `no image series found in ...` | The folder holds no readable DICOM images |
| `... holds N image series: give a folder with the T2 series only` | Put the T2 series alone in a folder |
| `... has shape ...: one 3-D volume is needed` | A 4-D file (for example diffusion or time series) |
| `... has no usable orientation in its header` | The header is broken. Export the scan again |
| `... is empty: every voxel has the same value` | Wrong or damaged file |
| `... looks like CT (values far below zero)` | These methods need T2-weighted MRI |
| `... covers ... mm: a scan of the whole head is needed` | The scan covers only part of the head |

## Preprocessing

`STOPPED` means a check failed; `NOT USED` means the scan could not be prepared. Look at `<case>/preprocessing` if it exists.

| Message | Cause and solution |
| --- | --- |
| `brain volume ... cm3 is outside 800 to 2200 cm3` | Brain extraction failed, wrong voxel size in the header, or a small (child's) brain |
| `the brain overlaps the atlas by ... only` | Registration or brain extraction failed |
| `the brain fits the atlas better when it is turned over` | The orientation in the header is wrong |
| `the registration changed the volume by a factor of ...` | Registration failed, or the voxel size is wrong |
| `no brain was found` | Not a head scan, or a very unusual one |
| `FSL is not installed (... not found). Set FSLDIR, use the container, or give prepared scans` | Python installation without FSL |
| `flirt failed: ...` or `fast failed: ...` | Read the text after it. A full disk is one cause |
| `a prepared scan has 240 x 240 x 155 voxels of 1 mm; this one has ...` | Leave `--preprocessed` out |
| `the skull has not been removed. Leave --preprocessed out` | As it says |

`--force` runs a scan that failed a check. Every result then says so. Do this only after looking at the images.

## Running

| Message | Cause and solution |
| --- | --- |
| `no GPU can be used. In a container add --nv to the start line, or choose --device cpu` | As it says |
| `GPU: none found, methods will run slowly on the CPU` | `--nv` is missing, or there is no usable GPU |
| `the GPU has too little free memory for this method` | Close other programs that use the GPU, or add `--device cpu` |
| `the method stopped: killed, most likely because the main memory is full` | Use a computer with more memory, or fewer scans at once |
| `the method stopped: ...` | The last lines are the real error. Report them |
| `... is not empty. Give a new output folder` | Results are never overwritten. Choose another name |
| `cannot write to ... In a container bind a folder: --bind $PWD:/work` | The output folder is read only |
| `unknown method ... Known: ...` | Use a name from `mirto list` |
| `... is not in this installation: its weights or its code are missing` | Python installation: `mirto weights fetch` and `mirto upstream fetch` |
| `no weights found. Fetch them with: mirto weights fetch` | The same |
| `no released weights for: ...` | Check the method name |
| `.../... is missing` or `is damaged or changed` (`weights verify`) | Fetch the weights again |

## Training and fine-tuning

`<output>/training/log.txt` holds everything the training code printed.

| Problem | Cause and solution |
| --- | --- |
| `CUDA out of memory` in the log | Start again in a new output folder with a smaller `--batch` |
| The training was interrupted | Start the same command again: it goes on after the last finished step |
| Other settings are wanted for a started training | Choose a new output folder |

## `mirto check`

A `FAILED` line means that a map differs from the stored one by more than the limit, or that a method did not finish. The lines
above say why. Keep the results with `--output folder` and report them.

## Containers

| Problem | Cause and solution |
| --- | --- |
| `apptainer: command not found` | Try `singularity`, or `module load apptainer` or `module load singularity` |
| `no space left on device` while starting | Some installations unpack the image into `/tmp`. Set `APPTAINER_TMPDIR` or `SINGULARITY_TMPDIR` to a folder with plenty of room |
| The GPU is not found, although `--nv` is given | The NVIDIA driver of the computer may be too old for CUDA 12.6, which the image uses. Update it, or add `--device cpu` |
| No menu, only the list of methods | There is no terminal (a batch job). Give a command |

## Exit codes

For scripts: 0 means all went well. 1 means that a scan was not used, a method failed or a check failed: the messages and
`summary.csv` say which. 2 means a wrong option or unusable input. 130 means stopped by hand.

## Asking for help

Open an issue with the command and the full output. Remove names and paths that identify people, and do not attach scans.
