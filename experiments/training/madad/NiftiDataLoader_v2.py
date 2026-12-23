"""
NIfTI-based Medical Dataset Loader for MAD-AD - Memory Efficient Version.

This version uses memory-mapping to avoid loading entire volumes into RAM.
Designed for large datasets like MOOD (500+ volumes x 256MB each).
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset
from glob import glob
import albumentations as A
import nibabel as nib
import h5py
from scipy.ndimage import zoom
import warnings

warnings.filterwarnings("ignore")


def normalize_intensity(data, percentile_low=1, percentile_high=99):
    """Normalize intensity to 0-1 using percentile clipping."""
    non_zero = data[data > 0]
    if len(non_zero) == 0:
        return np.zeros_like(data, dtype=np.float32)
    
    p_low = np.percentile(non_zero, percentile_low)
    p_high = np.percentile(non_zero, percentile_high)
    
    data = np.clip(data, p_low, p_high)
    data = (data - p_low) / (p_high - p_low + 1e-8)
    return data.astype(np.float32)


def resize_slice(slice_2d, target_size, order=1):
    """Resize a 2D slice to target size."""
    if slice_2d.shape[0] == target_size and slice_2d.shape[1] == target_size:
        return slice_2d
    zoom_factors = (target_size / slice_2d.shape[0], target_size / slice_2d.shape[1])
    return zoom(slice_2d, zoom_factors, order=order)


class NiftiSliceDataset(Dataset):
    """
    Memory-efficient dataset that loads 2D axial slices from 3D NIfTI volumes.
    
    Uses a pre-computed index of (volume_path, slice_idx) and loads slices 
    on-the-fly using nibabel's memory-mapping feature.
    
    For training/validation: Uses healthy brain volumes (IXI, MOOD) from NIfTI
    For testing: Uses BraTS tumor volumes from HDF5 files with segmentation masks
    """
    
    # HDF5 file paths for test data
    H5_BASE = os.environ.get('H5_BASE', './data/h5')
    H5_T1 = f"{H5_BASE}/brats_t1_fast.h5"
    H5_T2 = f"{H5_BASE}/brats_t2_fast.h5"
    H5_GT = f"{H5_BASE}/brats_tumor_gt.h5"
    
    def __init__(self, mode, data_config, modality="T2", transform=None, 
                 image_size=256, augment=True, slice_range=(0.15, 0.85),
                 min_brain_fraction=0.05, test_source="fast", **kwargs):
        """
        Args:
            mode: 'train', 'val', or 'test'
            data_config: Dict with keys 'raw_dir', 'seg_dir', 'brats_dir' (for test)
            modality: 'T1', 'T2', or 'T1T2'
            transform: Optional transform
            image_size: Target image size (default: 256)
            augment: Whether to apply data augmentation
            slice_range: Fraction of volume depth to use (skip edge slices)
            min_brain_fraction: Minimum brain content to include a slice
        """
        self.mode = mode
        self.modality = modality
        self.transform = transform
        self.image_size = image_size
        self.augment = augment and mode == 'train'
        self.slice_range = slice_range
        self.min_brain_fraction = min_brain_fraction
        self.test_source = test_source.lower()
        
        # Slice index: list of (vol_path, seg_path, slice_idx, modality_label)
        self.slice_index = []
        
        if mode == 'test':
            self._build_test_index(data_config)
        elif data_config.get('source') == 'fast':
            self._build_train_val_index_h5(data_config)
        else:
            self._build_train_val_index(data_config)
        
        if len(self.slice_index) == 0:
            raise Exception(f'No data found for mode={mode}, modality={modality}')
        
        print(f"Loaded {len(self.slice_index)} {mode} slices")
        
        # Setup augmentation
        if self.augment:
            self.aug = A.Compose([
                A.Affine(rotate=(-5, 5), p=0.5),
                A.Affine(translate_px={"x": (-8, 8), "y": (-8, 8)}, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
            ])
    
    def _build_train_val_index(self, data_config):
        """Build index for training/validation from healthy brain volumes."""
        raw_dir = data_config['raw_dir']
        volume_paths = sorted(glob(os.path.join(raw_dir, '*.nii.gz')))
        
        if len(volume_paths) == 0:
            raise Exception(f"No NIfTI files found in {raw_dir}")
        
        # Split into train/val (90/10)
        np.random.seed(42)
        indices = np.random.permutation(len(volume_paths))
        split_idx = int(len(volume_paths) * 0.9)
        
        if self.mode == 'train':
            selected_paths = [volume_paths[i] for i in indices[:split_idx]]
        else:  # val
            selected_paths = [volume_paths[i] for i in indices[split_idx:]]
        
        print(f"Building index from {len(selected_paths)} volumes...")
        
        for i, vol_path in enumerate(selected_paths):
            if (i + 1) % 100 == 0:
                print(f"  Indexed {i+1}/{len(selected_paths)} volumes...")
            
            # Determine modality label
            if self.modality == "T1T2":
                if '-T1' in vol_path or '_T1' in vol_path:
                    mod_label = "T1"
                elif '-T2' in vol_path or '_T2' in vol_path:
                    mod_label = "T2"
                else:
                    mod_label = self.modality
            else:
                mod_label = self.modality
            
            try:
                # Just read header to get dimensions (very fast)
                vol_img = nib.load(vol_path)
                n_slices = vol_img.shape[2]
                start_slice = int(n_slices * self.slice_range[0])
                end_slice = int(n_slices * self.slice_range[1])
                
                for slice_idx in range(start_slice, end_slice):
                    self.slice_index.append((vol_path, None, slice_idx, mod_label))
            except Exception as e:
                print(f"Warning: Could not read {vol_path}: {e}")
    
    def _build_train_val_index_h5(self, data_config):
        """Build index for training/validation from FAST HDF5 files."""
        h5_path = data_config['h5_path']
        
        with h5py.File(h5_path, 'r') as h5f:
            subject_keys = sorted(h5f.keys())
            n_subjects = len(subject_keys)
        
        # Split into train/val (90/10)
        np.random.seed(42)
        indices = np.random.permutation(n_subjects)
        split_idx = int(n_subjects * 0.9)
        
        if self.mode == 'train':
            selected_keys = [subject_keys[i] for i in indices[:split_idx]]
        else:
            selected_keys = [subject_keys[i] for i in indices[split_idx:]]
        
        print(f"Building HDF5 index from {len(selected_keys)} / {n_subjects} subjects in {os.path.basename(h5_path)}...")
        
        with h5py.File(h5_path, 'r') as h5f:
            for i, subject_id in enumerate(selected_keys):
                if (i + 1) % 200 == 0:
                    print(f"  Indexed {i+1}/{len(selected_keys)} subjects...")
                vol_shape = h5f[subject_id].shape
                n_slices = vol_shape[2]
                start_slice = int(n_slices * self.slice_range[0])
                end_slice = int(n_slices * self.slice_range[1])
                
                for slice_idx in range(start_slice, end_slice):
                    self.slice_index.append((h5_path, None, slice_idx, self.modality, subject_id))
    
    def _build_test_index(self, data_config):
        """Build index for testing from BraTS data using selected source."""
        if self.test_source == "raw":
            self._build_test_index_raw(data_config)
        else:
            self._build_test_index_fast(data_config)

    def _build_test_index_fast(self, data_config):
        """Build index for testing from BraTS HDF5 FAST files with segmentation."""
        # Determine which HDF5 file to use based on modality
        if self.modality == "T1":
            h5_path = self.H5_T1
        elif self.modality == "T2":
            h5_path = self.H5_T2
        else:  # T1T2
            h5_path = self.H5_T1
        
        print(f"Loading BraTS test data from HDF5: {h5_path}")
        print(f"Ground truth from: {self.H5_GT}")
        
        # Open HDF5 to get subject list and dimensions
        with h5py.File(h5_path, 'r') as h5f:
            subject_keys = sorted(h5f.keys())
            print(f"Found {len(subject_keys)} subjects in HDF5")
            
            for subject_id in subject_keys:
                vol_shape = h5f[subject_id].shape
                n_slices = vol_shape[2]  # Shape is (240, 240, depth)
                start_slice = int(n_slices * self.slice_range[0])
                end_slice = int(n_slices * self.slice_range[1])
                
                # Use modality label (for T1T2, mark as T1)
                mod_label = "T1" if self.modality in ["T1", "T1T2"] else "T2"
                
                for slice_idx in range(start_slice, end_slice):
                    # Store: (subject_id, slice_idx, mod_label) - h5_path is class attribute
                    self.slice_index.append((subject_id, slice_idx, mod_label))

    def _build_test_index_raw(self, data_config):
        """Build index for testing from BraTS raw NIfTI volumes with segmentation."""
        brats_dir = data_config.get('brats_dir', os.environ.get('DATASETS_BASE', './data') + '/BraTS')
        brats_raw = os.path.join(brats_dir, 'BraTS_raw')
        subject_dirs = sorted(glob(os.path.join(brats_raw, 'BraTS20_Training_*')))

        if len(subject_dirs) == 0:
            raise Exception(f"No BraTS subjects found in {brats_raw}")

        print(f"Loading BraTS test data from RAW NIfTI: {len(subject_dirs)} subjects")

        if self.modality == "T1":
            modalities_to_load = [("t1", "T1")]
        elif self.modality == "T2":
            modalities_to_load = [("t2", "T2")]
        else:
            # Keep RAW and FAST evaluation comparable for T1T2 checkpoints.
            modalities_to_load = [("t1", "T1")]

        for subject_dir in subject_dirs:
            subject_id = os.path.basename(subject_dir)
            seg_path = os.path.join(subject_dir, f'{subject_id}_seg.nii.gz')

            for file_mod, mod_label in modalities_to_load:
                vol_path = os.path.join(subject_dir, f'{subject_id}_{file_mod}.nii.gz')

                if not os.path.exists(vol_path):
                    continue

                try:
                    vol_img = nib.load(vol_path)
                    n_slices = vol_img.shape[2]
                    start_slice = int(n_slices * self.slice_range[0])
                    end_slice = int(n_slices * self.slice_range[1])

                    seg_file = seg_path if os.path.exists(seg_path) else None

                    for slice_idx in range(start_slice, end_slice):
                        self.slice_index.append((vol_path, seg_file, slice_idx, mod_label))
                except Exception as e:
                    print(f"Warning: Could not read {vol_path}: {e}")
    
    def __len__(self):
        return len(self.slice_index)
    
    def __getitem__(self, idx):
        if self.mode == 'test':
            return self._getitem_test(idx)
        elif len(self.slice_index[idx]) == 5:
            return self._getitem_train_val_h5(idx)
        else:
            return self._getitem_train_val(idx)
    
    def _getitem_train_val(self, idx):
        """Load a slice for training/validation (from NIfTI)."""
        vol_path, seg_path, slice_idx, mod_label = self.slice_index[idx]
        
        # Load only the required slice using memory mapping
        try:
            # Use mmap_mode='r' for memory-mapped access (read-only)
            vol_data = nib.load(vol_path).dataobj[..., slice_idx].astype(np.float32)
        except Exception as e:
            # Fallback: load full volume and extract slice
            vol = nib.load(vol_path).get_fdata().astype(np.float32)
            vol_data = vol[:, :, slice_idx]
        
        img_slice = vol_data
        brain_mask = (img_slice > 0).astype(np.float32)
        
        # Normalize and resize
        img_slice = normalize_intensity(img_slice)
        img_slice = img_slice * brain_mask
        img_slice = resize_slice(img_slice, self.image_size, order=1)
        brain_mask = resize_slice(brain_mask, self.image_size, order=0)
        brain_mask = (brain_mask > 0.5).astype(np.float32)
        
        # No segmentation for train/val (healthy brains)
        segmentation = np.zeros((self.image_size, self.image_size), dtype=np.float32)
        
        # Apply augmentation
        if self.augment:
            transformed = self.aug(image=img_slice, masks=[brain_mask])
            img_slice = transformed['image']
            brain_mask = transformed['masks'][0]
        
        # Normalize to [-1, 1] range
        img_slice = (img_slice - 0.5) / 0.5
        
        # Convert to tensors
        img_tensor = torch.from_numpy(img_slice[np.newaxis, ...].copy()).float()
        
        return img_tensor, brain_mask.astype(np.float32), segmentation.astype(np.float32)
    
    def _getitem_train_val_h5(self, idx):
        """Load a slice for training/validation from FAST HDF5 files."""
        h5_path, _, slice_idx, mod_label, subject_id = self.slice_index[idx]
        
        with h5py.File(h5_path, 'r') as h5f:
            img_slice = h5f[subject_id][:, :, slice_idx].astype(np.float32)
        
        brain_mask = (img_slice > 0).astype(np.float32)
        
        # Normalize and resize
        img_slice = normalize_intensity(img_slice)
        img_slice = img_slice * brain_mask
        img_slice = resize_slice(img_slice, self.image_size, order=1)
        brain_mask = resize_slice(brain_mask, self.image_size, order=0)
        brain_mask = (brain_mask > 0.5).astype(np.float32)
        
        # No segmentation for train/val (healthy brains)
        segmentation = np.zeros((self.image_size, self.image_size), dtype=np.float32)
        
        # Apply augmentation
        if self.augment:
            transformed = self.aug(image=img_slice, masks=[brain_mask])
            img_slice = transformed['image']
            brain_mask = transformed['masks'][0]
        
        # Normalize to [-1, 1] range
        img_slice = (img_slice - 0.5) / 0.5
        
        # Convert to tensors
        img_tensor = torch.from_numpy(img_slice[np.newaxis, ...].copy()).float()
        
        return img_tensor, brain_mask.astype(np.float32), segmentation.astype(np.float32)
    
    def _getitem_test(self, idx):
        if self.test_source == "raw":
            return self._getitem_test_raw(idx)
        return self._getitem_test_fast(idx)

    def _getitem_test_fast(self, idx):
        """Load a slice for testing from FAST HDF5 files."""
        subject_id, slice_idx, mod_label = self.slice_index[idx]
        
        # Determine which HDF5 file to use
        if self.modality == "T1" or self.modality == "T1T2":
            h5_img_path = self.H5_T1
        else:
            h5_img_path = self.H5_T2
        
        # Load image slice from HDF5
        with h5py.File(h5_img_path, 'r') as h5f:
            img_slice = h5f[subject_id][:, :, slice_idx].astype(np.float32)
        
        # Load ground truth slice from HDF5
        with h5py.File(self.H5_GT, 'r') as h5f:
            gt_slice = h5f[subject_id][:, :, slice_idx].astype(np.float32)
        
        brain_mask = (img_slice > 0).astype(np.float32)
        
        # Normalize and resize
        img_slice = normalize_intensity(img_slice)
        img_slice = img_slice * brain_mask
        img_slice = resize_slice(img_slice, self.image_size, order=1)
        brain_mask = resize_slice(brain_mask, self.image_size, order=0)
        brain_mask = (brain_mask > 0.5).astype(np.float32)
        
        # Resize segmentation (binary, so use nearest neighbor)
        segmentation = resize_slice(gt_slice, self.image_size, order=0)
        segmentation = (segmentation > 0.5).astype(np.float32)
        
        # Normalize to [-1, 1] range
        img_slice = (img_slice - 0.5) / 0.5
        
        # Convert to tensors
        img_tensor = torch.from_numpy(img_slice[np.newaxis, ...].copy()).float()
        
        return img_tensor, brain_mask.astype(np.float32), segmentation.astype(np.float32), subject_id, slice_idx

    def _getitem_test_raw(self, idx):
        """Load a slice for testing from RAW NIfTI files."""
        vol_path, seg_path, slice_idx, mod_label = self.slice_index[idx]

        try:
            vol_data = nib.load(vol_path).dataobj[..., slice_idx].astype(np.float32)
        except Exception:
            vol = nib.load(vol_path).get_fdata().astype(np.float32)
            vol_data = vol[:, :, slice_idx]

        img_slice = vol_data
        brain_mask = (img_slice > 0).astype(np.float32)

        img_slice = normalize_intensity(img_slice)
        img_slice = img_slice * brain_mask
        img_slice = resize_slice(img_slice, self.image_size, order=1)
        brain_mask = resize_slice(brain_mask, self.image_size, order=0)
        brain_mask = (brain_mask > 0.5).astype(np.float32)

        if seg_path is not None:
            try:
                seg_data = nib.load(seg_path).dataobj[..., slice_idx].astype(np.float32)
            except Exception:
                seg_vol = nib.load(seg_path).get_fdata().astype(np.float32)
                seg_data = seg_vol[:, :, slice_idx]

            seg_slice = (seg_data > 0).astype(np.float32)
            segmentation = resize_slice(seg_slice, self.image_size, order=0)
            segmentation = (segmentation > 0.5).astype(np.float32)
        else:
            segmentation = np.zeros((self.image_size, self.image_size), dtype=np.float32)

        img_slice = (img_slice - 0.5) / 0.5
        img_tensor = torch.from_numpy(img_slice[np.newaxis, ...].copy()).float()
        subject_id = os.path.basename(os.path.dirname(vol_path))

        return img_tensor, brain_mask.astype(np.float32), segmentation.astype(np.float32), subject_id, slice_idx


class NiftiDatasetConfig:
    """Configuration class for NIfTI dataset paths."""
    
    # Base directories
    DATASETS_BASE = os.environ.get('DATASETS_BASE', './data')
    T1_BASE = f"{DATASETS_BASE}/T1_only"
    T2_BASE = f"{DATASETS_BASE}/T2_only"
    T1T2_BASE = f"{DATASETS_BASE}/T1T2_combined"
    BRATS_BASE = f"{DATASETS_BASE}/BraTS"
    H5_BASE = os.environ.get('H5_BASE', './data/h5')
    
    # Dataset configurations
    DATASETS = {
        # T2-only datasets (IXI)
        "IXI_3T": {
            "raw_dir": f"{T2_BASE}/IXI_3T/raw",
            "modality": "T2",
            "description": "IXI 3T T2-weighted images only"
        },
        "IXI_15T": {
            "raw_dir": f"{T2_BASE}/IXI_15T/raw",
            "modality": "T2",
            "description": "IXI 1.5T T2-weighted images only"
        },
        "IXI_combined": {
            "raw_dir": f"{T2_BASE}/IXI_combined/raw",
            "modality": "T2",
            "description": "IXI 3T + 1.5T T2-weighted images combined"
        },
        
        # T1-only datasets (MOOD)
        "MOOD_3T": {
            "raw_dir": f"{T1_BASE}/MOOD_3T/raw",
            "modality": "T1",
            "description": "MOOD 3T T1-weighted images only"
        },
        "MOOD_IXI_3T": {
            "raw_dir": f"{T1_BASE}/MOOD_IXI_3T/raw",
            "modality": "T1",
            "description": "MOOD + IXI 3T T1-weighted images combined"
        },
        "MOOD_IXI_3T_15T": {
            "raw_dir": f"{T1_BASE}/MOOD_IXI_3T_15T/raw",
            "modality": "T1",
            "description": "MOOD + IXI 3T + 1.5T T1-weighted images combined"
        },
        
        # T1+T2 combined datasets
        "MOOD_IXI_3T_T1T2": {
            "raw_dir": f"{T1T2_BASE}/MOOD_IXI_3T_T1T2/raw",
            "modality": "T1T2",
            "description": "MOOD T1 + IXI 3T T2 combined"
        },
        "MOOD_IXI_all": {
            "raw_dir": f"{T1T2_BASE}/MOOD_IXI_all/raw",
            "modality": "T1T2",
            "description": "MOOD T1 + IXI (3T+1.5T) T2 combined (all data)"
        },
        
        # FAST (FSL-FAST HDF5) training datasets
        "FAST_MOOD_IXI_3T_15T": {
            "h5_path": f"{H5_BASE}/mood_ixi_3t_15t_seg.h5",
            "modality": "T1",
            "source": "fast",
            "description": "FAST: MOOD + IXI 3T + 1.5T T1 (HDF5)"
        },
        "FAST_IXI_combined": {
            "h5_path": f"{H5_BASE}/ixi_3t_15t_t2_seg.h5",
            "modality": "T2",
            "source": "fast",
            "description": "FAST: IXI 3T + 1.5T T2 combined (HDF5)"
        },
        "FAST_MOOD_IXI_all": {
            "h5_path": f"{H5_BASE}/mood_ixi_seg.h5",
            "modality": "T1T2",
            "source": "fast",
            "description": "FAST: MOOD + IXI all combined (HDF5)"
        },
    }
    
    @classmethod
    def get_config(cls, dataset_name):
        """Get configuration for a specific dataset."""
        if dataset_name not in cls.DATASETS:
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(cls.DATASETS.keys())}")
        
        config = cls.DATASETS[dataset_name].copy()
        config['brats_dir'] = cls.BRATS_BASE
        return config
    
    @classmethod
    def list_datasets(cls):
        """List all available datasets."""
        for name, config in cls.DATASETS.items():
            print(f"{name}: {config['description']} ({config['modality']})")


def create_nifti_dataloaders(dataset_name, batch_size=32, image_size=256, 
                              num_workers=4, pin_memory=True):
    """
    Create train, validation, and test data loaders for a specific dataset.
    
    Args:
        dataset_name: Name of the dataset configuration
        batch_size: Batch size for training
        image_size: Target image size
        num_workers: Number of workers for data loading
        pin_memory: Whether to pin memory for GPU transfer
        
    Returns:
        train_loader, val_loader, test_loader
    """
    from torch.utils.data import DataLoader
    
    config = NiftiDatasetConfig.get_config(dataset_name)
    modality = config['modality']
    
    print(f"Creating data loaders for {dataset_name}...")
    print(f"  Modality: {modality}")
    print(f"  Raw data: {config['raw_dir']}")
    
    # Create datasets
    train_dataset = NiftiSliceDataset(
        mode='train',
        data_config=config,
        modality=modality,
        image_size=image_size,
        augment=True,
    )
    
    val_dataset = NiftiSliceDataset(
        mode='val',
        data_config=config,
        modality=modality,
        image_size=image_size,
        augment=False,
    )
    
    test_dataset = NiftiSliceDataset(
        mode='test',
        data_config=config,
        modality=modality,
        image_size=image_size,
        augment=False,
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=True if num_workers > 0 else False,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False,
    )
    
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='IXI_3T', 
                        help='Dataset name')
    parser.add_argument('--list', action='store_true',
                        help='List available datasets')
    args = parser.parse_args()
    
    if args.list:
        NiftiDatasetConfig.list_datasets()
    else:
        print(f"\nTesting dataset: {args.dataset}")
        train_loader, val_loader, test_loader = create_nifti_dataloaders(
            args.dataset, batch_size=4, num_workers=2
        )
        
        print(f"\nTrain batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        print(f"Test batches: {len(test_loader)}")
        
        # Test one batch - train returns (image, brain_mask, segmentation) tuple
        img, brain_mask, segmentation = next(iter(train_loader))
        print(f"\nTrain batch:")
        print(f"  Image shape: {img.shape}")
        print(f"  Brain mask shape: {brain_mask.shape}")
        print(f"  Segmentation shape: {segmentation.shape}")
        print(f"  Image range: [{img.min():.2f}, {img.max():.2f}]")
        
        # Test one batch from test loader - returns (image, brain_mask, segmentation, subject_id)
        img, brain_mask, segmentation, subj_id = next(iter(test_loader))
        print(f"\nTest batch:")
        print(f"  Image shape: {img.shape}")
        print(f"  Brain mask shape: {brain_mask.shape}")
        print(f"  Segmentation shape: {segmentation.shape}")
        print(f"  Subject IDs: {subj_id[:4]}...")
        print(f"  Image range: [{img.min():.2f}, {img.max():.2f}]")
