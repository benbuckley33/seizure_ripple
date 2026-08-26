import numpy as np

data = '/media/ben2X/E057real_catgt_lfp.npy'

# Load without mmap since it's pickled — mmap can't work on
# pickled/object data anyway (it needs fixed-size numeric records)
arr = np.load(data, allow_pickle=True)

print(f"Type: {type(arr)}")
print(f"Dtype: {arr.dtype}")
print(f"Shape: {arr.shape}")

# If it's an object array, look at what's actually inside
if arr.dtype == object:
    print(f"arr.item() type (if 0-d): {type(arr.item()) if arr.ndim == 0 else 'not 0-d'}")
    if arr.ndim == 0:
        inner = arr.item()
        print(f"Inner type: {type(inner)}")
        if isinstance(inner, dict):
            print(f"Keys: {inner.keys()}")
        elif hasattr(inner, 'shape'):
            print(f"Inner shape: {inner.shape}, dtype: {inner.dtype}")