"""One command to retrieve authorized real thumbnails and train the exploratory CNN."""
import argparse
import subprocess
import sys
from pathlib import Path
from prepare_real import SOURCE

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--confirm-terms', action='store_true')
    p.add_argument('--epochs', type=int, default=15)
    args = p.parse_args()
    if not args.confirm_terms or args.epochs < 1:
        p.error('Review dataset terms, then pass --confirm-terms and a positive epoch count.')
    if not (ROOT / 'data' / 'thumbnails' / 'dataset.json').is_file():
        subprocess.run([sys.executable, str(ROOT/'prepare_real.py'), '--confirm-terms'], check=True, cwd=ROOT)
    subprocess.run([sys.executable, str(ROOT/'train.py'), '--mode', 'thumbnail', '--data', 'data/thumbnails', '--source', SOURCE, '--epochs', str(args.epochs)], check=True, cwd=ROOT)

if __name__ == '__main__': main()
