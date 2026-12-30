# Recommendations and limitations

Points to know before you use the methods on your own data. Notes on single methods are on the page [Methods](methods.md).

## Other contrasts

The research was done on T2-weighted scans only. You are welcome to test the methods on other contrasts, and we would be interested in the
results: please tell us in an [issue](https://github.com/soumickmj/MIRTO/issues). For another contrast,
[calibrate](thresholds.md#calibrate-on-your-dataset) the method first, or [train it](training.md) on scans of that contrast.

## Slice thickness

We recommend slices of 3 mm or thinner. This is based on our experiments so far.

## Check the prepared scans

!!! warning "The automatic checks can miss some errors"
    MIRTO [checks every scan](input-data.md#checks-that-stop-a-scan), but it can miss a scan that is mirrored left to right, a scan of
    another contrast, and small errors of the brain extraction or the registration. Look at the pictures in `report.html` before you use a
    result, and make sure that the orientation in the header of your files is right.

## Small lesions

As discussed in the [paper](https://arxiv.org/abs/2610.02136), small lesions are a known limitation of the methods. Further experiments are
needed in this direction.

## Thresholds and scanners

Thresholds may shift with the scanner. [Thresholds and calibration](thresholds.md) explains how to check this and how to find a threshold
for your data.

## CPU and GPU

UCCD, cDDPM, MAD-AD, IterMask3D and StRegA can give different maps on a CPU and on a GPU. These methods use random numbers. The seed is
fixed, but the random number generators of CPU and GPU turn the same seed into different numbers. On the same kind of device, the same scan
gives the same map. Run all scans that you want to compare on the same kind of device, and use that kind for the calibration too.
