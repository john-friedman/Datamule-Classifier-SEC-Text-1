"""Split safetensors files into byte parts strictly below 50 MB.

Example: python experiments/split_weights.py models/mini/model.safetensors --replace
The inference loader rejoins these parts in memory; no index file is needed.
"""
import argparse
import hashlib
from pathlib import Path


PART_BYTES = 49_000_000


def split_weights(source, replace=False):
    source = Path(source)
    size = source.stat().st_size
    if size < 50_000_000:
        return []
    if list(source.parent.glob(source.name+'.part-*')):
        raise FileExistsError(f'Weight parts already exist beside {source}')
    count = (size+PART_BYTES-1)//PART_BYTES
    parts = [source.with_name(f'{source.name}.part-{i:05d}-of-{count:05d}')
             for i in range(1, count+1)]
    original_hash = hashlib.sha256()
    with source.open('rb') as stream:
        for part in parts:
            data = stream.read(PART_BYTES)
            original_hash.update(data)
            with part.open('xb') as output:
                output.write(data)
    restored_hash = hashlib.sha256()
    for part in parts:
        if not 0 < part.stat().st_size < 50_000_000:
            raise ValueError(f'Invalid part size: {part}')
        restored_hash.update(part.read_bytes())
    if sum(part.stat().st_size for part in parts) != size or restored_hash.digest() != original_hash.digest():
        raise ValueError(f'Weight part verification failed for {source}')
    if replace:
        source.unlink()
    return parts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', nargs='+', type=Path)
    parser.add_argument('--replace', action='store_true', help='Remove originals after SHA-256 verification')
    args = parser.parse_args()
    for source in args.sources:
        for part in split_weights(source, args.replace):
            print(f'{part}: {part.stat().st_size:,} bytes')
