"""Local-only educational image analysis application."""
from pathlib import Path
from io import BytesIO
import base64
import logging
import json
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader, select_autoescape
import torch
from model import CLASSES, LABELS, HistologyCNN, tensor_from_image, previews

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'models' / 'research.pt'
THUMBNAIL = ROOT / 'models' / 'thumbnail.pt'
DEMO = ROOT / 'models' / 'demo.pt'
from generate_demo import CLASSES as DEMO_CLASSES
MAX_BYTES = 8 * 1024 * 1024
app = FastAPI(title='Ovarian Histology Research Lab')
app.mount('/static', StaticFiles(directory=ROOT / 'static'), name='static')
env = Environment(loader=FileSystemLoader(ROOT / 'templates'), autoescape=select_autoescape(['html']))


def active_weights():
    return next((p for p in (WEIGHTS, THUMBNAIL) if p.is_file() and p.with_suffix('.json').is_file()), None)

def page(**context):
    return HTMLResponse(env.get_template('index.html').render(
        model_available=active_weights() is not None,
        demo_available=DEMO.is_file() and DEMO.with_suffix('.json').is_file(), **context))


def encode_image(image):
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


@app.get('/', response_class=HTMLResponse)
def home():
    return page()


@app.post('/analyze', response_class=HTMLResponse)
async def analyze(request: Request, file: UploadFile = File(...)):
    try:
        raw = await file.read(MAX_BYTES + 1)
    finally:
        await file.close()
    if not raw or len(raw) > MAX_BYTES:
        return page(error='Select a nonempty image no larger than 8 MB.')
    try:
        with Image.open(BytesIO(raw)) as source:
            if source.format not in ('JPEG', 'PNG') or source.width * source.height > 20_000_000:
                return page(error='Use a JPEG or PNG image of at most 20 megapixels.')
            image = source.convert('RGB')
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return page(error='The uploaded file is not a readable JPEG or PNG image.')
    images = {name: encode_image(value) for name, value in previews(image).items()}
    scores = None
    warning = 'No trained model is available. Only image preprocessing is shown.'
    weights = active_weights()
    if weights is not None:
        try:
            metadata = json.loads(weights.with_suffix('.json').read_text())
            if metadata.get('mode') != weights.stem or metadata.get('classes') != list(CLASSES):
                raise ValueError('Research model metadata does not match')
            model = HistologyCNN()
            model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
            model.eval()
            with torch.inference_mode():
                values = model(tensor_from_image(image).unsqueeze(0)).softmax(1)[0].tolist()
            scores = sorted([(LABELS[key], round(value * 100, 2)) for key, value in zip(CLASSES, values)],
                            key=lambda row: row[1], reverse=True)
            warning = 'Experimental model scores only; not a diagnosis, cancer stage, or measured accuracy.'
            if weights == THUMBNAIL:
                warning += ' Thumbnail model: patient-level independence is unverified.'
        except Exception:
            logging.exception('Unable to load or run the local research model')
            warning = 'The model could not be loaded. Only preprocessing results are available.'
    return page(images=images, scores=scores, warning=warning)


@app.post('/demo', response_class=HTMLResponse)
def demo():
    if not DEMO.is_file() or not DEMO.with_suffix('.json').is_file():
        return page(error='Demo model missing. See README for training instructions.')
    try:
        meta = json.loads(DEMO.with_suffix('.json').read_text())
        if meta.get('mode') != 'demo' or meta.get('classes') != list(DEMO_CLASSES):
            raise ValueError('Demo metadata does not match')
        with Image.open(ROOT / 'data' / 'demo' / 'test' / 'diagonal' / '000.png') as source:
            image = source.convert('RGB')
        model = HistologyCNN()
        model.load_state_dict(torch.load(DEMO, map_location='cpu', weights_only=True))
        model.eval()
        with torch.inference_mode():
            values = model(tensor_from_image(image).unsqueeze(0)).softmax(1)[0].tolist()
        scores = sorted([(key.title(), round(value*100, 2)) for key,value in zip(DEMO_CLASSES, values)], key=lambda row: row[1], reverse=True)
        return page(images={k:encode_image(v) for k,v in previews(image).items()}, scores=scores,
                    warning='DEMO ONLY — geometric patterns, not patient data or cancer predictions. Expected class: diagonal.',
                    demo_accuracy=round(meta['test']['accuracy']*100, 1))
    except Exception:
        logging.exception('Demo failed')
        return page(error='Demo could not run. Check the bundled files.')
