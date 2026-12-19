import io

from PIL import Image, ImageDraw
import pytest
import torch

from image_analysis import app as app_module


class FakeModel:
    """Stands in for the trained network so tests don't need the real checkpoint."""

    def __init__(self, value):
        self.value = value

    def __call__(self, front, back):
        return torch.full((front.shape[0],), float(self.value))


def card_photo(fmt="JPEG", size=(900, 1200)):
    """A light card-shaped rectangle on a dark background, like a card photographed on a table."""
    img = Image.new("RGB", size, (25, 25, 30))
    draw = ImageDraw.Draw(img)
    w, h = size
    # Card at 63:88 proportions, centred, about half the photo's width.
    cw = w // 2
    ch = int(cw * 88 / 63)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    draw.rectangle((x0, y0, x0 + cw, y0 + ch), fill=(235, 220, 120), outline=(250, 250, 250), width=6)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    buf.seek(0)
    return buf


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "_model", FakeModel(7.4))
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as c:
        yield c


@pytest.fixture
def make_photo():
    return card_photo
