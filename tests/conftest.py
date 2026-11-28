import json

import pytest
import torch
from PIL import Image

from dogcat.models import build_model


@pytest.fixture
def fake_dataset(tmp_path):
    """Tiny folder in the same layout as cats_and_dogs_filtered."""
    root = tmp_path / "cdf"
    for split, n in [("train", 20), ("validation", 6)]:
        for cls, color in [("cats", (200, 120, 40)), ("dogs", (40, 90, 200))]:
            d = root / split / cls
            d.mkdir(parents=True)
            for i in range(n):
                Image.new("RGB", (90 + i, 70), color).save(d / f"{cls}.{i}.jpg")
    return root


@pytest.fixture
def small_run(tmp_path, fake_dataset):
    """A 'finished run' directory with an untrained small_cnn, enough for predict/api."""
    cfg = {"name": "t", "model": "small_cnn", "img_size": 64, "width": 8,
           "data_root": str(fake_dataset), "split_file": str(tmp_path / "splits.json")}
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps(cfg))
    torch.save(build_model(cfg).state_dict(), run / "best.pt")
    return run
