"""Fetch the published thumbnail dataset and prepare exploratory splits."""
import argparse
import hashlib
import io
import json
import random
import shutil
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageOps
from model import CLASSES

ROOT = Path(__file__).resolve().parent
URL = 'https://huggingface.co/datasets/NouRed/UBC-OCEAN-Thumbnails/resolve/main/data/train-00000-of-00001-051b0543834c0951.parquet?download=true'
SOURCE = 'UBC-OCEAN (Bashashati et al., 2023), https://www.kaggle.com/competitions/UBC-OCEAN; thumbnail derivative: https://huggingface.co/datasets/NouRed/UBC-OCEAN-Thumbnails'


def prepare(rows, destination):
    groups = defaultdict(list)
    seen = {}
    for row in rows:
        label = row['label']
        if label not in CLASSES:
            raise ValueError(f'Unexpected label: {label}')
        raw = row['image']['bytes']
        if not raw:
            raise ValueError('Missing embedded image bytes')
        with Image.open(io.BytesIO(raw)) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
        digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        if digest in seen:
            if seen[digest] != label:
                raise ValueError('Identical image with conflicting labels')
            continue
        seen[digest] = label
        groups[label].append((digest, image))
    counts = {s: {} for s in ('train', 'val', 'test')}
    rng = random.Random(42)
    for label in CLASSES:
        items = groups[label]
        if len(items) < 5:
            raise ValueError(f'Not enough distinct images: {label}')
        items.sort(key=lambda item: item[0]); rng.shuffle(items)
        n = len(items); v = max(1, round(n * .15)); t = max(1, round(n * .15))
        for split, subset in [('train', items[v+t:]), ('val', items[:v]), ('test', items[v:v+t])]:
            target = destination / split / label; target.mkdir(parents=True)
            for digest, image in subset:
                image.save(target / (digest + '.png'))
            counts[split][label] = len(subset)
    (destination / 'dataset.json').write_text(json.dumps({'source': SOURCE, 'counts': counts, 'seed': 42, 'limitation': 'Image-level splits only; patient identifiers not supplied, patient leakage cannot be ruled out.'}, indent=2))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm-terms', action='store_true', help='Confirm you checked upstream terms and are authorized to use this dataset')
    parser.add_argument('--parquet', type=Path, help='Use a previously downloaded source parquet instead')
    args = parser.parse_args()
    if not args.confirm_terms:
        parser.error('Review upstream Kaggle rules and Hugging Face dataset terms first; then pass --confirm-terms.')
    import pyarrow.parquet as pq
    data = ROOT / 'data'; data.mkdir(exist_ok=True)
    destination = data / 'thumbnails'
    if destination.exists():
        raise SystemExit(f'{destination} already exists. Move it aside before re-preparing.')
    with tempfile.TemporaryDirectory(dir=data) as tmp:
        tmp = Path(tmp)
        path = args.parquet or tmp / 'source.parquet'
        if not args.parquet:
            print('Downloading published dataset (~40 MB)...', flush=True)
            request = urllib.request.Request(URL, headers={'User-Agent': 'OvarianHistologyResearch/4.0'})
            with urllib.request.urlopen(request, timeout=120) as response, path.open('wb') as out:
                shutil.copyfileobj(response, out)
        table = pq.read_table(path, columns=['image', 'label'])
        target = tmp / 'prepared'; target.mkdir()
        counts = prepare(table.to_pylist(), target)
        target.rename(destination)
    print(json.dumps(counts, indent=2))

if __name__ == '__main__':
    main()
