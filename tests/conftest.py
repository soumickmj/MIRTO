import nibabel as nib
import numpy as np
import pytest

from mirto.core.preprocess import AFFINE, ATLAS


@pytest.fixture(scope="session")
def atlas_scan(tmp_path_factory):
    """The T2 atlas itself, inside its brain mask: a scan that is prepared already."""
    t2 = np.asarray(nib.load(ATLAS / "sri24_t2.nii.gz").dataobj)
    brain = np.asarray(nib.load(ATLAS / "sri24_tissues.nii.gz").dataobj) > 0
    file = tmp_path_factory.mktemp("scan") / "Jane_Doe_T2.nii.gz"
    nib.save(nib.Nifti1Image((t2 * brain).astype(np.int16), AFFINE), file)
    return file
