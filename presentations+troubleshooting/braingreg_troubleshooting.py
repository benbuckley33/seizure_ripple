#!/usr/bin/env python3
"""
Reproduce brainreg's tif-stack loading step for the C1 channel, with
progress printed as it goes, so we can see exactly where (and whether)
it stalls -- rather than staring at a silent brainreg log for hours.

This script does the load two ways so we can compare:

  1. Sequential read of each file with tifffile, timing each one.
     This will tell us immediately if a *specific* file is slow/stuck,
     vs. it being generally slow throughout.

  2. (only if step 1 finishes) a dask-based array construction similar
     to what brainreg/brainio uses internally, to see if the stacking
     step itself is what stalls even when individual reads are fine.

Usage:
    python test_c1_load.py /media/shareShark/Ben_Imaging/"Ben lightsheet"/tiff/2/stitched_2_C1_Z000.tif

Pass the path to the FIRST file in the C1 stack (Z000) -- same as what
you'd give brainreg. The script will glob for the rest of the sequence
in the same directory.
"""
import sys
import os
import glob
import time

def find_stack_files(first_file_path):
    directory = os.path.dirname(first_file_path)
    basename = os.path.basename(first_file_path)
    if "_Z" not in basename:
        raise ValueError(f"Expected a '_Z<number>' pattern in filename: {basename}")
    prefix = basename.split("_Z")[0]
    pattern = os.path.join(directory, f"{prefix}_Z*.tif")
    files = sorted(glob.glob(pattern))
    return files

def sequential_read_test(files):
    import tifffile
    print(f"Found {len(files)} files. Starting sequential read test...\n", flush=True)
    total_start = time.time()
    slow_threshold_s = 5.0
    for i, f in enumerate(files):
        t0 = time.time()
        try:
            arr = tifffile.imread(f)
        except Exception as e:
            print(f"[{i:03d}] ERROR reading {f}: {e}", flush=True)
            continue
        dt = time.time() - t0
        flag = "  <-- SLOW" if dt > slow_threshold_s else ""
        if i % 10 == 0 or flag:
            print(f"[{i:03d}/{len(files)}] {os.path.basename(f)}  shape={arr.shape} dtype={arr.dtype}  {dt:.2f}s{flag}", flush=True)
        del arr
    total_dt = time.time() - total_start
    print(f"\nSequential read of all {len(files)} files took {total_dt:.1f}s total "
          f"({total_dt/len(files):.2f}s/file average).", flush=True)

def dask_stack_test(files):
    try:
        import dask.array as da
        from dask import delayed
        import tifffile
    except ImportError as e:
        print(f"Skipping dask test, missing package: {e}", flush=True)
        return

    print("\nStarting dask-backed stack construction test "
          "(mimics brainio's lazy array loading)...", flush=True)
    t0 = time.time()

    sample = tifffile.imread(files[0])
    shape, dtype = sample.shape, sample.dtype

    lazy_arrays = [delayed(tifffile.imread)(f) for f in files]
    dask_arrays = [da.from_delayed(la, shape=shape, dtype=dtype) for la in lazy_arrays]
    stack = da.stack(dask_arrays, axis=0)
    print(f"Dask array constructed (lazy, {time.time()-t0:.2f}s). "
          f"Shape: {stack.shape}", flush=True)

    print("Now forcing computation of the full stack (this is the part "
          "that mimics brainreg actually loading everything into memory)...",
          flush=True)
    t1 = time.time()
    computed = stack.compute()
    print(f"Full stack computed in {time.time()-t1:.1f}s. "
          f"Array shape: {computed.shape}, nbytes: {computed.nbytes/1e9:.1f} GB",
          flush=True)

def inspect_tiff_metadata(files):
    import tifffile
    import numpy as np

    print("\n" + "=" * 60)
    print("TIFF METADATA INSPECTION")
    print("=" * 60)

    indices = sorted(set([0, len(files) // 2, len(files) - 1]))

    print(f"\nTotal Z-slices: {len(files)}")
    print(f"First file: {os.path.basename(files[0])}")
    print(f"Last file:  {os.path.basename(files[-1])}")

    for i in indices:
        f = files[i]

        print(f"\n--- Slice {i}: {os.path.basename(f)} ---")

        with tifffile.TiffFile(f) as tif:
            page = tif.pages[0]

            print(f"Image shape:       {page.shape}")
            print(f"Data type:         {page.dtype}")
            print(f"Bits per sample:   {page.bitspersample}")
            print(f"Compression:       {page.compression}")

            # Print common TIFF resolution tags
            for tag_name in [
                "XResolution",
                "YResolution",
                "ResolutionUnit",
                "ImageDescription",
                "Software",
                "DateTime",
            ]:
                tag = page.tags.get(tag_name)

                if tag is not None:
                    value = tag.value
                    if tag_name == "ImageDescription" and isinstance(value, str):
                        value = value[:500]
                    print(f"{tag_name:20s} {value}")

            # Print any other potentially useful metadata tags
            print("\nOther TIFF tags:")
            for tag in page.tags.values():
                if tag.name not in [
                    "ImageWidth", "ImageLength",
                    "BitsPerSample", "Compression",
                    "PhotometricInterpretation",
                    "ImageDescription", "StripOffsets",
                    "RowsPerStrip", "StripByteCounts",
                    "XResolution", "YResolution",
                    "ResolutionUnit", "Software", "DateTime",
                ]:
                    print(f"  {tag.name}: {tag.value}")

    # Check whether all slices have matching dimensions
    shapes = []
    for f in files:
        with tifffile.TiffFile(f) as tif:
            shapes.append(tif.pages[0].shape)

    unique_shapes = set(shapes)

    print("\n--- Stack consistency ---")
    print(f"Unique slice shapes: {unique_shapes}")
    print(f"All slices same shape: {len(unique_shapes) == 1}")

    # Estimate memory footprint
    with tifffile.TiffFile(files[0]) as tif:
        page = tif.pages[0]
        bytes_per_slice = int(np.prod(page.shape)) * page.dtype.itemsize

    total_gb = bytes_per_slice * len(files) / 1e9

    print(f"Estimated uncompressed stack size: {total_gb:.2f} GB")
    print("=" * 60)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)

    first_file = sys.argv[1]
    if not os.path.exists(first_file):
        print(f"File not found: {first_file}")
        sys.exit(1)

    files = find_stack_files(first_file)
    if not files:
        print("No matching files found -- check the path/pattern.")
        sys.exit(1)

    inspect_tiff_metadata(files)
    sequential_read_test(files)
    dask_stack_test(files)