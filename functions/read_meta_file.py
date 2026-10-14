def read_meta_file(path):
    meta = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if '=' not in line:
                continue
            key, val = line.split('=', 1)
            meta[key.lstrip('~')] = val
        return meta