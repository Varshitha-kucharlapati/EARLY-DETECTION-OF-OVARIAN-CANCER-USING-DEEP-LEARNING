"""Create deterministic geometric images for software testing, not medical data."""
from pathlib import Path
import random
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent / 'data' / 'demo'
CLASSES = ('circles', 'horizontal', 'vertical', 'diagonal', 'grid')

def main():
    rng = random.Random(42)
    for split, count in [('train', 32), ('val', 8), ('test', 8)]:
        for j, label in enumerate(CLASSES):
            folder = ROOT / split / label
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                image = Image.new('RGB', (128, 128), (235, 235, 235))
                d = ImageDraw.Draw(image)
                color = (rng.randint(5, 45), rng.randint(10, 50), rng.randint(15, 55))
                shift = rng.randint(0, 9)
                for t in range(8, 120, 20):
                    a = t + shift
                    if j == 0:
                        for y in range(10, 120, 20):
                            d.ellipse((a-5, y-5, a+5, y+5), fill=color)
                    if j in (1, 4): d.line((0, a, 128, a), fill=color, width=5)
                    if j in (2, 4): d.line((a, 0, a, 128), fill=color, width=5)
                    if j == 3:
                        d.line((a-128, 0, a, 128), fill=color, width=5)
                        d.line((a, 0, a+128, 128), fill=color, width=5)
                for _ in range(100):
                    x, y = rng.randrange(128), rng.randrange(128)
                    d.point((x, y), fill=(rng.randrange(256),)*3)
                image.save(folder / f'{i:03d}.png')
    print('Created 240 non-medical geometric images.')

if __name__ == '__main__': main()
