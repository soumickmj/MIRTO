"""
H5 Dataset Creation for StRegA Training
========================================

Creates H5 files in the exact format expected by StRegA's IXI/MOOD dataloaders.

Expected OUTPUT structure:
    your_data.h5
    ├── 00000    # 3D volume, shape (X, Y, Z), dtype=float32, NOT normalized
    ├── 00001    # 3D volume
    ├── 00002
    └── ...

Key requirements for StRegA compatibility:
1. Keys at ROOT level (no region grouping)
2. 5-digit zero-padded keys: "00000", "00001", ...
3. Full 3D volumes (NOT pre-sliced 2D)
4. NOT pre-normalized (raw float32 values)
5. Any spatial shape - TorchIO extracts (256, 256, 1) patches during training

Usage:
    python prepare_h5_for_strega.py \
        --input-dir /path/to/nifti/files \
        --output-h5 /path/to/output.h5 \
        --pattern "*.nii.gz" \
        --compression 4
"""

import h5py
import nibabel as nib
import numpy as np
import os
import json
from pathlib import Path
from tqdm import tqdm
import argparse
import warnings
from collections import defaultdict

warnings.filterwarnings('ignore')


def load_nifti_volume(nifti_path):
    """
    Load a NIfTI file and return the 3D volume as float32.
    
    Does NOT normalize - StRegA normalizes during training with (x-min)/max.
    
    Args:
        nifti_path: Path to NIfTI file
    
    Returns:
        3D numpy array (X, Y, Z) as float32, or None if failed
    """
    try:
        img = nib.load(nifti_path)
        data = img.get_fdata().astype(np.float32)
        
        # Handle 4D volumes (take first component)
        if len(data.shape) == 4:
            data = data[..., 0]
        
        if len(data.shape) != 3:
            print(f"Warning: {nifti_path} has unexpected shape {data.shape}, skipping")
            return None
        
        return data
    
    except Exception as e:
        print(f"Error loading {nifti_path}: {e}")
        return None


def classify_file_source(filename):
    """Classify file source: MOOD, IXI-T1, IXI-T2, or BraTS"""
    filename = str(filename)
    if 'BraTS' in filename:
        if '_t2_seg' in filename:
            return 'BraTS-T2-seg'
        elif '_t2' in filename:
            return 'BraTS-T2'
        elif '_t1ce' in filename:
            return 'BraTS-T1ce'
        elif '_t1' in filename:
            return 'BraTS-T1'
        elif '_flair' in filename:
            return 'BraTS-FLAIR'
        return 'BraTS'
    elif 'IXI' in filename:
        if 'T1' in filename or '-T1_' in filename:
            return 'IXI-T1'
        elif 'T2' in filename or '_T2' in filename:
            return 'IXI-T2'
    return 'MOOD'


def create_strega_h5(
    input_dir: str,
    output_h5_path: str,
    file_pattern: str = '*.nii.gz',
    compression_level: int = 4,
    estimate_only: bool = False
):
    """
    Create H5 file in StRegA-compatible format.
    
    Args:
        input_dir: Directory containing NIfTI files
        output_h5_path: Output H5 file path
        file_pattern: Glob pattern to match files
        compression_level: 0-9 (0=none, 9=max compression)
        estimate_only: Just count files without creating H5
    
    Returns:
        Summary dict with statistics
    """
    input_path = Path(input_dir)
    files = sorted(list(input_path.glob(file_pattern)))
    
    if not files:
        print(f"No files matching '{file_pattern}' found in {input_dir}")
        return None
    
    print(f"Found {len(files)} files matching '{file_pattern}'")
    
    # Classify by source
    files_by_source = defaultdict(list)
    for f in files:
        source = classify_file_source(f.name)
        files_by_source[source].append(f)
    
    print("\nFiles by source:")
    for source, file_list in sorted(files_by_source.items()):
        print(f"  {source}: {len(file_list)} files")
    
    if estimate_only:
        print("\n--- ESTIMATION MODE (not creating file) ---")
        
        # Sample a few files to estimate sizes
        sample_files = files[::max(1, len(files)//5)][:5]
        total_voxels = 0
        shapes = []
        
        print(f"\nSampling {len(sample_files)} files...")
        for f in sample_files:
            vol = load_nifti_volume(f)
            if vol is not None:
                total_voxels += vol.size
                shapes.append(vol.shape)
                print(f"  {f.name}: shape {vol.shape}")
        
        avg_voxels = total_voxels / len(sample_files) if sample_files else 0
        estimated_total_voxels = int(avg_voxels * len(files))
        estimated_size_gb = (estimated_total_voxels * 4) / (1024**3)  # float32 = 4 bytes
        
        print(f"\nEstimated for {len(files)} volumes:")
        print(f"  Sample shapes: {shapes}")
        print(f"  Uncompressed size: ~{estimated_size_gb:.2f} GB")
        print(f"  With compression (level {compression_level}): ~{estimated_size_gb * 0.3:.2f} GB")
        
        return {'estimated_files': len(files), 'estimated_size_gb': estimated_size_gb}
    
    # Create H5 file
    print(f"\nCreating {output_h5_path}...")
    print(f"Compression level: {compression_level}")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(output_h5_path)), exist_ok=True)
    
    successful = 0
    failed = 0
    source_counts = defaultdict(int)
    
    with h5py.File(output_h5_path, 'w') as h5f:
        for i, file_path in enumerate(tqdm(files, desc="Processing volumes")):
            vol = load_nifti_volume(file_path)
            
            if vol is None:
                failed += 1
                continue
            
            # Create 5-digit zero-padded key at ROOT level
            key = str(successful).zfill(5)
            
            # Store 3D volume - NOT normalized, NOT sliced
            h5f.create_dataset(
                key,
                data=vol,
                dtype=np.float32,
                compression='gzip' if compression_level > 0 else None,
                compression_opts=compression_level if compression_level > 0 else None
            )
            
            source = classify_file_source(file_path.name)
            source_counts[source] += 1
            successful += 1
        
        # Store metadata as attributes (optional, for reference)
        h5f.attrs['total_volumes'] = successful
        h5f.attrs['compression_level'] = compression_level
        h5f.attrs['source_distribution'] = json.dumps(dict(source_counts))
        h5f.attrs['format'] = 'StRegA-compatible'
        h5f.attrs['description'] = '3D volumes with 5-digit keys at root level'
    
    # Get file size
    file_size_gb = os.path.getsize(output_h5_path) / (1024**3)
    
    # Summary
    summary = {
        'output_file': output_h5_path,
        'file_size_gb': file_size_gb,
        'total_volumes': successful,
        'failed': failed,
        'compression_level': compression_level,
        'source_distribution': dict(source_counts),
        'key_format': '5-digit zero-padded (00000, 00001, ...)',
        'data_format': '3D float32 volumes, NOT normalized'
    }
    
    print("\n" + "=" * 70)
    print("StRegA-COMPATIBLE H5 CREATION COMPLETE")
    print("=" * 70)
    print(f"Total volumes: {successful}")
    print(f"Failed: {failed}")
    print(f"File size: {file_size_gb:.2f} GB")
    print(f"Compression: level {compression_level}")
    print(f"Source distribution: {dict(source_counts)}")
    print(f"Key range: 00000 to {str(successful-1).zfill(5)}")
    print(f"Output file: {output_h5_path}")
    print("=" * 70)
    
    # Print usage example
    print("\nUSAGE IN StRegA:")
    print("-" * 70)
    print(f"""
from dataloaders.dataset import HDF5BrainDataset
import torchio as tio

# Training set (first 85% of volumes)
n_train = int({successful} * 0.85)
train_indices = list(range(n_train))
val_indices = list(range(n_train, {successful}))

trainset = HDF5BrainDataset(
    data_path='{output_h5_path}',
    indices=train_indices,
    lazypatch=True
)

# TorchIO Queue for 2D patch sampling
patch_queue = tio.data.Queue(
    subjects_dataset=trainset,
    max_length=512,
    samples_per_volume=256,
    sampler=tio.data.UniformSampler(patch_size=(256, 256, 1)),
)
""")
    print("-" * 70)
    
    return summary


def inspect_h5(h5_path):
    """Inspect an H5 file to verify StRegA compatibility."""
    print(f"\nInspecting: {h5_path}")
    print("=" * 70)
    
    with h5py.File(h5_path, 'r') as f:
        keys = list(f.keys())
        print(f"Total datasets: {len(keys)}")
        
        # Check key format
        sample_keys = keys[:5]
        print(f"Sample keys: {sample_keys}")
        
        # Check if keys are 5-digit format
        is_valid_format = all(len(k) == 5 and k.isdigit() for k in keys)
        print(f"Keys are 5-digit format: {'YES' if is_valid_format else 'NO'}")
        
        # Check for region grouping (should NOT exist)
        has_groups = any(isinstance(f[k], h5py.Group) for k in keys[:10])
        print(f"Has region grouping: {'YES (not StRegA compatible)' if has_groups else 'NO (good)'}")
        
        # Sample volume info
        if keys:
            sample_key = keys[0]
            sample = f[sample_key]
            print(f"\nSample volume '{sample_key}':")
            print(f"  Shape: {sample.shape}")
            print(f"  Dtype: {sample.dtype}")
            print(f"  Is 3D: {'YES' if len(sample.shape) == 3 else 'NO'}")
            
            data = sample[()]
            print(f"  Value range: [{data.min():.4f}, {data.max():.4f}]")
            print(f"  Is normalized [0,1]: {'Possibly' if 0 <= data.min() and data.max() <= 1 else 'Raw values (good)'}")
        
        # Attributes
        if f.attrs:
            print(f"\nAttributes: {dict(f.attrs)}")
        
        # Verdict
        print("\n" + "-" * 70)
        if is_valid_format and not has_groups and len(sample.shape) == 3:
            print("FILE IS StRegA-COMPATIBLE")
        else:
            print("FILE IS NOT StRegA-COMPATIBLE")
            if not is_valid_format:
                print("   - Keys should be 5-digit zero-padded (00000, 00001, ...)")
            if has_groups:
                print("   - Should not have region grouping, volumes at root level")
            if len(sample.shape) != 3:
                print("   - Volumes should be 3D, not pre-sliced")
        print("-" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create StRegA-compatible H5 dataset from NIfTI files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create H5 from segmented brain files
  python prepare_h5_for_strega.py \\
      --input-dir /path/to/nifti \\
      --output-h5 /path/to/output.h5 \\
      --pattern "*seg*.nii.gz"
  
  # Estimate size without creating file
  python prepare_h5_for_strega.py \\
      --input-dir /path/to/nifti \\
      --output-h5 dummy.h5 \\
      --estimate
  
  # Inspect existing H5 file
  python prepare_h5_for_strega.py --inspect /path/to/existing.h5
"""
    )
    parser.add_argument('--input-dir', type=str,
                        help='Directory with NIfTI files')
    parser.add_argument('--output-h5', type=str,
                        help='Output H5 file path')
    parser.add_argument('--pattern', type=str, default='*.nii.gz',
                        help='File pattern to match (default: *.nii.gz)')
    parser.add_argument('--compression', type=int, default=4, choices=range(10),
                        help='Compression level 0-9 (default: 4)')
    parser.add_argument('--estimate', action='store_true',
                        help='Just estimate size without creating file')
    parser.add_argument('--inspect', type=str,
                        help='Inspect an existing H5 file for StRegA compatibility')
    
    args = parser.parse_args()
    
    if args.inspect:
        inspect_h5(args.inspect)
    elif args.input_dir and args.output_h5:
        create_strega_h5(
            input_dir=args.input_dir,
            output_h5_path=args.output_h5,
            file_pattern=args.pattern,
            compression_level=args.compression,
            estimate_only=args.estimate
        )
    else:
        parser.print_help()

