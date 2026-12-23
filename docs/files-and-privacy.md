# Files and privacy

What MIRTO writes, and which of these files can hold a name.

| Output | Content |
| --- | --- |
| NIfTI images and maps | A new header with geometry only, no DICOM field. In the prepared images the brain extraction has removed the face |
| `result.json`, `slices.csv`, `summary.csv`, `preprocessing.json` | Numbers, method information, geometry |
| `report.html` | Pictures of the brain and numbers |
| **`case_key.csv`** | **The input paths, which may carry names. Do not share it** |
| `NOT_ANALYSED.txt`, `FAILED.txt`, the screen, job logs | Error messages can quote file names and paths |

Cases are called `case_001`, `case_002` and so on. With `--keep-names` the names of the input files or folders are used for the case
folders, the report title and `summary.csv`, and no `case_key.csv` is written.

**Temporary files.** Converted and skull-stripped images are written to the temporary folder of the system and removed afterwards. A
run that is killed may leave them behind.

**Network.** The container needs no network, and downloads and telemetry of Hugging Face are switched off in it. In a Python
installation, `mirto weights fetch`, `mirto upstream fetch` and the first run of HD-BET download files. Nothing is uploaded.
