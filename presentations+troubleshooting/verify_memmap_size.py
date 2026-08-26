import os

def verify_memmap_size(filepath, downsample_factor=30, chunk_size=1000000, pad_length=3000):
    """
    Dry run to verify the memmap size calculation matches actual write requirements.
    Returns True if sizes match, False otherwise.
    """
    file_size = os.path.getsize(filepath)
    total_values = file_size // 2
    rows = total_values // 385
    
    # Calculate allocated size
    downsampled_rows = 0
    for start_idx in range(0, rows, chunk_size):
        end_idx = min(start_idx + chunk_size, rows)
        chunk_rows = end_idx - start_idx
        downsampled_rows += (chunk_rows + downsample_factor -1) // downsample_factor
    
    print(f'Total rows: {rows}')
    print(f'Allocated downsampled rows: {downsampled_rows}')
    print(f'Chunk size: {chunk_size}')
    
    # Simulate what will actually be written
    write_ptr = 0
    chunk_info = []
    
    for i, start_idx in enumerate(range(0, rows, chunk_size)):
        end_idx = min(start_idx + chunk_size, rows)
        chunk_rows = end_idx - start_idx
        
        # This is what will actually be downsampled
        n_down = (chunk_rows + downsample_factor - 1) // downsample_factor
        
        chunk_info.append({
            'chunk': i+1,
            'start_idx': start_idx,
            'end_idx': end_idx,
            'chunk_rows': chunk_rows,
            'downsampled': n_down,
            'write_start': write_ptr,
            'write_end': write_ptr + n_down
        })
        
        write_ptr += n_down
    
    # Display results
    print(f'\n=== Dry Run Results ===')
    print(f'Total chunks: {len(chunk_info)}')
    print(f'Total downsampled rows to write: {write_ptr}')
    print(f'Allocated memmap size: {downsampled_rows}')
    
    if write_ptr <= downsampled_rows:
        print(f'✓ SUCCESS: Will fit with {downsampled_rows - write_ptr} rows to spare')
        success = True
    else:
        print(f'✗ FAILURE: Need {write_ptr - downsampled_rows} more rows!')
        success = False
    
    # Show first few and last few chunks
    print(f'\nFirst 3 chunks:')
    for info in chunk_info[:3]:
        print(f"  Chunk {info['chunk']}: rows {info['start_idx']}-{info['end_idx']} "
              f"({info['chunk_rows']} rows) → {info['downsampled']} downsampled "
              f"(write to {info['write_start']}-{info['write_end']})")
    
    if len(chunk_info) > 6:
        print(f'  ... ({len(chunk_info) - 6} chunks omitted) ...')
    
    print(f'\nLast 3 chunks:')
    for info in chunk_info[-3:]:
        print(f"  Chunk {info['chunk']}: rows {info['start_idx']}-{info['end_idx']} "
              f"({info['chunk_rows']} rows) → {info['downsampled']} downsampled "
              f"(write to {info['write_start']}-{info['write_end']})")
    
    return success, write_ptr, downsampled_rows