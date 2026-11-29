"""Labels must come from folder names, so mislabelling is impossible by construction.

These tests turn the project's main debugging lesson into checks:
the shipped label mapping was corrupt, and a stray .ipynb_checkpoints folder
once occupied a class id.
"""
import numpy as np
import pytest
from PIL import Image

import build_dataset


@pytest.mark.parametrize(
    "folder, expected",
    [
        ("Ain_Start", "Ain"),
        ("Ain_Middle", "Ain"),
        ("Ain_End", "Ain"),
        ("Ain_Isolated", "Ain"),
        ("Lam_Alf_Isolated", "Lam_Alf"),
        ("Zero", "Zero"),          # digits have no positional forms
    ],
)
def test_base_name_strips_only_positional_suffixes(folder, expected):
    assert build_dataset.base_name(folder) == expected


def _write_images(folder, n, value):
    folder.mkdir(parents=True)
    for i in range(n):
        Image.new("L", (40, 40), color=value).save(folder / f"{i}.jpg")


@pytest.fixture
def tiny_dataset(tmp_path, monkeypatch):
    """A miniature HMBD layout, each letter drawn with its own grey level."""
    dataset = tmp_path / "Dataset"
    _write_images(dataset / "Ain_Start", 2, value=10)
    _write_images(dataset / "Ain_End", 3, value=10)
    _write_images(dataset / "Baa_Isolated", 2, value=200)
    _write_images(dataset / ".ipynb_checkpoints", 4, value=120)  # junk folder

    cache = tmp_path / "hmbd_cache.npz"
    monkeypatch.setattr(build_dataset, "DATASET_DIR", dataset)
    monkeypatch.setattr(build_dataset, "CACHE_PATH", cache)
    build_dataset.main()
    return np.load(cache)


def test_hidden_folders_never_become_classes(tiny_dataset):
    names = [str(n) for n in tiny_dataset["names"]]
    assert names == ["Ain", "Baa"]
    assert len(tiny_dataset["y"]) == 7          # the 4 junk images are ignored


def test_positional_forms_collapse_into_one_class(tiny_dataset):
    y = tiny_dataset["y"]
    assert (y == 0).sum() == 5                  # Ain_Start + Ain_End
    assert (y == 1).sum() == 2                  # Baa_Isolated


def test_every_image_carries_its_own_folders_label(tiny_dataset):
    X, y = tiny_dataset["X"], tiny_dataset["y"]
    # Ain images were drawn at grey 10, Baa at grey 200 (JPEG adds small noise).
    assert np.all(np.abs(X[y == 0].mean(axis=1) - 10) < 5)
    assert np.all(np.abs(X[y == 1].mean(axis=1) - 200) < 5)
