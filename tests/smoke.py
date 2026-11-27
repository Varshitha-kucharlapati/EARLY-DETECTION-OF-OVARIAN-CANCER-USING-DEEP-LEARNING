import asyncio
from io import BytesIO
from PIL import Image
import httpx
import torch
from app import app
from model import HistologyCNN, tensor_from_image

async def run():
    image = Image.new('RGB', (32, 32), 'white')
    assert HistologyCNN()(tensor_from_image(image).unsqueeze(0)).shape == (1, 5)
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        home = await client.get('/')
        assert home.status_code == 200 and 'Image analysis' in home.text
        valid = await client.post('/analyze', files={'file': ('sample.png', buffer.getvalue(), 'image/png')})
        assert valid.status_code == 200 and 'Image transformations' in valid.text
        assert 'data:image/png;base64,' in valid.text
        assert 'No trained model' in valid.text
        demo = await client.post('/demo')
        assert demo.status_code == 200 and 'DEMO ONLY' in demo.text and 'Held-out geometric-pattern test accuracy' in demo.text
        assert 'Expected class: diagonal' in demo.text and 'Clear cell carcinoma' not in demo.text
        invalid = await client.post('/analyze', files={'file': ('bad.png', b'not an image', 'image/png')})
        assert invalid.status_code == 200 and 'not a readable' in invalid.text
    print('Smoke tests passed: homepage, valid/invalid uploads and CNN output shape.')

if __name__ == '__main__':
    asyncio.run(run())
