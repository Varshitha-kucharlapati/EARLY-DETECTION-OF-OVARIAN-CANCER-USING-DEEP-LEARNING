"""Small research CNN and shared image preprocessing."""
from PIL import Image, ImageOps, ImageFilter
import numpy as np
import torch
from torch import nn

CLASSES = ('CC', 'EC', 'HGSC', 'LGSC', 'MC')
LABELS = {'CC': 'Clear cell carcinoma', 'EC': 'Endometrioid carcinoma',
          'HGSC': 'High-grade serous carcinoma', 'LGSC': 'Low-grade serous carcinoma',
          'MC': 'Mucinous carcinoma'}
SIZE = 128

class HistologyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 4, 64),
                                  nn.ReLU(), nn.Dropout(0.25), nn.Linear(64, len(CLASSES)))

    def forward(self, x):
        return self.head(self.features(x))


def tensor_from_image(image):
    rgb = ImageOps.fit(image.convert('RGB'), (SIZE, SIZE))
    data = np.array(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(data.transpose(2, 0, 1).copy())


def previews(image):
    rgb = image.convert('RGB').copy()
    rgb.thumbnail((640, 640))
    gray = ImageOps.grayscale(rgb)
    edges = gray.filter(ImageFilter.FIND_EDGES)
    threshold = gray.point(lambda x: 255 if x >= 128 else 0)
    return {'Uploaded image': rgb, 'Grayscale': gray, 'Edge filter': edges,
            'Binary threshold': threshold}
