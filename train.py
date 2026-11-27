"""Train a CNN with separate train, validation and held-out test sets."""
import argparse, hashlib, json, csv
from pathlib import Path
from collections import Counter
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from model import CLASSES, HistologyCNN, tensor_from_image
from generate_demo import CLASSES as DEMO_CLASSES

ROOT = Path(__file__).resolve().parent

class ImageDataset(Dataset):
    def __init__(self, folder, classes):
        self.items = []
        for i, label in enumerate(classes):
            files = sorted(p for p in (folder / label).rglob('*')
                           if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
            if not files: raise ValueError(f'Missing images for {folder / label}')
            self.items.extend((p, i) for p in files)
    def __len__(self): return len(self.items)
    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as image: return tensor_from_image(image), label

def validate_splits(datasets, root, manifest=None):
    # Exact duplicate checks do not replace patient-level separation.
    seen = {}
    patients = {}
    if manifest:
        with manifest.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                path = row['path'].replace('\\', '/')
                if not row['patient_id'].strip() or path in patients:
                    raise ValueError('Missing patient ID or duplicate path in manifest')
                patients[path] = row['patient_id'].strip()
    groups = {}
    for split, dataset in datasets.items():
        for path, _ in dataset.items:
            key = hashlib.sha256(path.read_bytes()).hexdigest()
            if key in seen and seen[key] != split: raise ValueError('Duplicate image across splits')
            seen[key] = split
            if manifest:
                patient = patients.get(path.relative_to(root).as_posix())
                if not patient: raise ValueError(f'Missing patient ID: {path}')
                if patient in groups and groups[patient] != split: raise ValueError('Patient overlaps splits')
                groups[patient] = split

def evaluate(model, loader):
    matrix = torch.zeros((5, 5), dtype=torch.int64)
    model.eval()
    with torch.inference_mode():
        for x, y in loader:
            for actual, predicted in zip(y.tolist(), model(x).argmax(1).tolist()):
                matrix[actual, predicted] += 1
    recall = matrix.diag() / matrix.sum(1).clamp(min=1)
    precision = matrix.diag() / matrix.sum(0).clamp(min=1)
    f1 = 2*precision*recall / (precision+recall).clamp(min=1e-12)
    return {'macro_precision': float(precision.mean()), 'macro_f1': float(f1.mean()), 'accuracy': float(matrix.diag().sum() / matrix.sum()), 'macro_recall': float(recall.mean()),
            'confusion_matrix': matrix.tolist()}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--mode', choices=['demo','research','thumbnail'], required=True)
    p.add_argument('--patient-manifest', type=Path)
    p.add_argument('--source', help='Real dataset citation and license')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=16)
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1: p.error('Positive epochs and batch size required')
    if args.mode == 'research' and not (args.patient_manifest and args.source):
        p.error('Research training requires a patient manifest and source/license citation')
    if args.mode == 'thumbnail' and not args.source:
        p.error('Thumbnail training requires a dataset source citation')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    classes = DEMO_CLASSES if args.mode == 'demo' else CLASSES
    datasets = {s: ImageDataset(args.data / s, classes) for s in ('train','val','test')}
    validate_splits(datasets, args.data, args.patient_manifest)
    loaders = {s: DataLoader(d, batch_size=args.batch_size, shuffle=s=='train') for s,d in datasets.items()}
    model = HistologyCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    weights = torch.tensor([len(datasets['train']) / (5 * Counter(y for _,y in datasets['train'].items)[i]) for i in range(5)])
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    best = -1
    out = ROOT / 'models' / (args.mode + '.pt')
    out.parent.mkdir(exist_ok=True)
    history = []
    for epoch in range(args.epochs):
        model.train()
        for x, y in loaders['train']:
            optimizer.zero_grad(); loss_fn(model(x),y).backward(); optimizer.step()
        result = evaluate(model, loaders['val']); history.append(result)
        if result['macro_recall'] > best:
            best = result['macro_recall']; torch.save(model.state_dict(), out)
        print(f'Epoch {epoch+1}: validation accuracy {result["accuracy"]:.1%}', flush=True)
    model.load_state_dict(torch.load(out, weights_only=True, map_location='cpu'))
    report = {'mode':args.mode, 'classes':list(classes), 'source':args.source or 'Procedurally generated geometric test patterns; no medical data',
              'counts':{s:len(d) for s,d in datasets.items()}, 'validation_history':history, 'test':evaluate(model,loaders['test']), 'seed':42, 'split_limitation': 'Patient independence unverified; exploratory image-level scores only' if args.mode == 'thumbnail' else None}
    out.with_suffix('.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report['test']), flush=True)

if __name__ == '__main__': main()
