import io

from PIL import Image
import pytest
import torch
from werkzeug.datastructures import FileStorage

from image_analysis import app as app_module
from image_analysis.modeling.train import TwoViewNet
from tests.conftest import FakeModel


def post_cards(client, front, back):
    data = {}
    if front is not None:
        data["front"] = (front, "front.jpg")
    if back is not None:
        data["back"] = (back, "back.jpg")
    return client.post("/api/predict", data=data, content_type="multipart/form-data")


# --- API ---------------------------------------------------------------------


def test_health_reports_model_state(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.get_json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert "model_version" in body


def test_predict_returns_grade_and_crops(client, make_photo):
    res = post_cards(client, make_photo(), make_photo())
    assert res.status_code == 200
    body = res.get_json()
    assert body["grade_raw"] == pytest.approx(7.4)
    assert body["grade_rounded"] == 7
    assert body["front_cropped"] and body["back_cropped"]
    assert body["front_crop"].startswith("data:image/jpeg;base64,")
    assert body["inference_ms"] >= 0


@pytest.mark.parametrize("raw, expected", [(12.3, 10), (-4.0, 1)])
def test_predictions_are_clamped_to_grade_scale(client, make_photo, monkeypatch, raw, expected):
    monkeypatch.setattr(app_module, "_model", FakeModel(raw))
    body = post_cards(client, make_photo(), make_photo()).get_json()
    assert body["grade_rounded"] == expected


def test_png_uploads_are_accepted(client, make_photo):
    res = post_cards(client, make_photo("PNG"), make_photo("PNG"))
    assert res.status_code == 200


def test_missing_side_is_rejected(client, make_photo):
    res = post_cards(client, make_photo(), None)
    assert res.status_code == 400
    assert "both" in res.get_json()["error"]


def test_non_image_is_rejected(client, make_photo):
    res = post_cards(client, io.BytesIO(b"not an image"), make_photo())
    assert res.status_code == 400


def test_oversized_upload_returns_json_413(client, make_photo):
    app_module.app.config["MAX_CONTENT_LENGTH"] = 1024
    try:
        res = post_cards(client, make_photo(), make_photo())
    finally:
        app_module.app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
    assert res.status_code == 413
    assert "error" in res.get_json()


def test_missing_checkpoint_returns_503(client, make_photo, monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "_model", None)
    monkeypatch.setattr(app_module, "CKPT", tmp_path / "missing.pt")
    monkeypatch.delenv("MODEL_REPO", raising=False)
    res = post_cards(client, make_photo(), make_photo())
    assert res.status_code == 503


# --- Preprocessing -------------------------------------------------------------


def test_auto_crop_finds_card_on_dark_background(make_photo):
    img = Image.open(make_photo()).convert("RGB")
    cropped, found = app_module.auto_crop(img)
    assert found
    # The card is 450x628 inside a 900x1200 photo; the crop should be close to that.
    assert 430 <= cropped.width <= 500
    assert 600 <= cropped.height <= 690


def test_auto_crop_falls_back_when_no_card():
    blank = Image.new("RGB", (800, 1000), (128, 128, 128))
    cropped, found = app_module.auto_crop(blank)
    assert not found
    assert cropped.size == blank.size


def test_landscape_photo_is_rotated_to_portrait(make_photo):
    tensor, _, _ = app_module.prepare(FileStorage(make_photo(size=(1200, 900))))
    assert tensor.shape == (1, 3, 512, 352)


# --- Model -------------------------------------------------------------------


def test_two_view_net_outputs_one_score_per_card():
    model = TwoViewNet(pretrained=False).eval()
    x = torch.randn(2, 3, 512, 352)
    with torch.no_grad():
        out = model(x, x)
    assert out.shape == (2,)
