# Command reference

The output of `mirto --help` and of each command, version 0.3.0. In the container, everything after the image name is one of these
commands.

## mirto

```text
usage: mirto [-h] [--version] command ...

MIRTO 0.3.0 Research use only.

positional arguments:
  command
    menu        choose everything step by step
    list        the methods of this installation
    info        everything about one method
    infer       run methods on scans: maps, masks and a report
    preprocess  only prepare scans: skull stripping and registration to SRI24
    train       train a method on scans of healthy people
    finetune    train the released weights further on scans of healthy people
    calibrate   make the thresholds of your own network again, from other scans of healthy people
    convert     turn a checkpoint of the training code of the authors into a network for MIRTO
    check       test this installation on a built-in scan
    licences    licences and how to cite
    weights     download or verify the weights (not needed in the containers)
    upstream    download the code of the authors at the tested version (not needed in the
                containers)

options:
  -h, --help    show this help message and exit
  --version     show program's version number and exit

Without a command, in a terminal: a menu.
```

## mirto menu

```text
usage: mirto menu [-h]

choose everything step by step

options:
  -h, --help  show this help message and exit
```

## mirto list

```text
usage: mirto list [-h]

the methods of this installation

options:
  -h, --help  show this help message and exit
```

## mirto info

```text
usage: mirto info [-h] method

everything about one method

positional arguments:
  method

options:
  -h, --help  show this help message and exit
```

## mirto infer

```text
usage: mirto infer [-h] (--input SCAN | --input-folder FOLDER) --output FOLDER
                   [--device auto|cuda|cpu] [--keep-names] [--force] --method NAME [NAME ...]
                   [--weights FOLDER] [--preprocessed] [--budget {5,10,20,40} | --threshold Z]
                   [--min-volume CM3]

run methods on scans: maps, masks and a report

options:
  -h, --help            show this help message and exit
  --input SCAN          T2 scan: a NIfTI file, or the folder of one DICOM series
  --input-folder FOLDER
                        folder of scans: NIfTI files, or one subfolder per scan
  --output FOLDER       new folder for the results
  --device auto|cuda|cpu
                        default: the GPU if there is one
  --keep-names          name the results after the input files instead of case_001, case_002, ...
  --force               go on although a scan failed a check; every result says so
  --method NAME [NAME ...]
                        one or more methods, or all
  --weights FOLDER      a network of your own, from mirto train or finetune, in place of the
                        released one
  --preprocessed        the scans are skull-stripped and in SRI24 space (as in BraTS)
  --budget {5,10,20,40}
                        threshold with this mean false-positive volume in cm3 on our validation
                        scans (default 20)
  --threshold Z         own threshold, in standard deviations
  --min-volume CM3      a volume is called anomalous above this volume over the threshold, and a
                        slice above its share of it (default: the budget)
```

## mirto train

```text
usage: mirto train [-h] --method NAME --data FOLDER --output FOLDER [--preprocessed]
                   [--epochs EPOCHS] [--iterations ITERATIONS] [--batch BATCH] [--rate RATE]

train a method on scans of healthy people

options:
  -h, --help            show this help message and exit
  --method NAME
  --data FOLDER         T2 scans of healthy people. A tenth of them is kept for the calibration
  --output FOLDER       folder for the network. The same command again goes on with a training
                        that was stopped
  --preprocessed        the scans are skull-stripped and in SRI24 space (as in BraTS)
  --epochs EPOCHS       length of the training
  --iterations ITERATIONS
                        the same for SCRD4AD and Dinomaly2
  --batch BATCH         slices (IterMask3D: volumes) per step. Lower it if the GPU memory is full
  --rate RATE           learning rate
```

## mirto finetune

```text
usage: mirto finetune [-h] --method NAME --data FOLDER --output FOLDER [--preprocessed]
                      [--weights FOLDER] [--lora [RANK]] [--epochs EPOCHS]
                      [--iterations ITERATIONS] [--batch BATCH] [--rate RATE]

train the released weights further on scans of healthy people

options:
  -h, --help            show this help message and exit
  --method NAME
  --data FOLDER         T2 scans of healthy people. A tenth of them is kept for the calibration
  --output FOLDER       folder for the network. The same command again goes on with a training
                        that was stopped
  --preprocessed        the scans are skull-stripped and in SRI24 space (as in BraTS)
  --weights FOLDER      a network of your own to start from (default: the released weights)
  --lora [RANK]         LoRA: keep the weights fixed and train a small addition of this rank
                        (without a number: 8)
  --epochs EPOCHS       length of the training
  --iterations ITERATIONS
                        the same for SCRD4AD and Dinomaly2
  --batch BATCH         slices (IterMask3D: volumes) per step. Lower it if the GPU memory is full
  --rate RATE           learning rate
```

## mirto calibrate

```text
usage: mirto calibrate [-h] --method NAME --weights FOLDER --data FOLDER [--preprocessed]
                       [--device auto|cuda|cpu]

make the thresholds of your own network again, from other scans of healthy people

options:
  -h, --help            show this help message and exit
  --method NAME
  --weights FOLDER      folder of the network. The thresholds are written there
  --data FOLDER         T2 scans of healthy people that were not used for training
  --preprocessed        the scans are skull-stripped and in SRI24 space (as in BraTS)
  --device auto|cuda|cpu
```

## mirto convert

```text
usage: mirto convert [-h] --method NAME --checkpoint FILE --output FOLDER

turn a checkpoint of the training code of the authors into a network for MIRTO

options:
  -h, --help         show this help message and exit
  --method NAME
  --checkpoint FILE  from a trusted source: it can hold program code
  --output FOLDER
```

## mirto preprocess

```text
usage: mirto preprocess [-h] (--input SCAN | --input-folder FOLDER) --output FOLDER
                        [--device auto|cuda|cpu] [--keep-names] [--force]

only prepare scans: skull stripping and registration to SRI24

options:
  -h, --help            show this help message and exit
  --input SCAN          T2 scan: a NIfTI file, or the folder of one DICOM series
  --input-folder FOLDER
                        folder of scans: NIfTI files, or one subfolder per scan
  --output FOLDER       new folder for the results
  --device auto|cuda|cpu
                        default: the GPU if there is one
  --keep-names          name the results after the input files instead of case_001, case_002, ...
  --force               go on although a scan failed a check; every result says so
```

## mirto check

```text
usage: mirto check [-h] [--method NAME [NAME ...]] [--device auto|cuda|cpu] [--output FOLDER]

test this installation on a built-in scan

options:
  -h, --help            show this help message and exit
  --method NAME [NAME ...]
  --device auto|cuda|cpu
  --output FOLDER       keep the results here
```

## mirto licences

```text
usage: mirto licences [-h]

licences and how to cite

options:
  -h, --help  show this help message and exit
```

## mirto weights

```text
usage: mirto weights [-h] [--method NAME [NAME ...]] [--folder FOLDER] {fetch,verify}

download or verify the weights (not needed in the containers)

positional arguments:
  {fetch,verify}

options:
  -h, --help            show this help message and exit
  --method NAME [NAME ...]
  --folder FOLDER
```

## mirto upstream

```text
usage: mirto upstream [-h] [--method NAME [NAME ...]] [--folder FOLDER] {fetch}

download the code of the authors at the tested version (not needed in the containers)

positional arguments:
  {fetch}

options:
  -h, --help            show this help message and exit
  --method NAME [NAME ...]
  --folder FOLDER
```
