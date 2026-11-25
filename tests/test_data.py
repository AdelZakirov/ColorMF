import numpy as np

from colormf.data import adm_center_crop


def test_adm_center_crop_repeated_box_then_bicubic_geometry():
    # Large non-square input forces two BOX reductions before the final resize.
    image = np.arange(1024 * 768 * 3, dtype=np.uint32).reshape(1024, 768, 3)
    image = (image % 256).astype(np.uint8)
    cropped = adm_center_crop(image, 128)
    assert cropped.shape == (128, 128, 3)
    # A one-shot bicubic resize is intentionally not the official result.
    import cv2
    stretched = cv2.resize(image, (128, 128), interpolation=cv2.INTER_CUBIC)
    assert not np.array_equal(cropped, stretched)


def _dataset_with_flaky_reads(tmp_path, monkeypatch, failures):
    import cv2
    import pytest  # noqa: F401
    from colormf import data as data_module

    image_path = tmp_path / "img.png"
    cv2.imwrite(str(image_path), np.full((300, 280, 3), 120, np.uint8))
    real_imread = cv2.imread
    calls = {"n": 0}

    def flaky_imread(path, flags=None):
        calls["n"] += 1
        return None if calls["n"] <= failures else real_imread(path, flags)

    monkeypatch.setattr(data_module.cv2, "imread", flaky_imread)
    monkeypatch.setattr(data_module.time, "sleep", lambda seconds: None)
    return data_module.PaletteDataset(paths=[str(image_path)], size=(256, 256)), calls


def test_transient_read_failures_are_retried(tmp_path, monkeypatch):
    dataset, calls = _dataset_with_flaky_reads(tmp_path, monkeypatch, failures=3)
    _, image = dataset.load_rgb(0)
    assert image.shape == (256, 256, 3) and calls["n"] == 4


def test_persistent_read_failure_still_raises(tmp_path, monkeypatch):
    import pytest
    dataset, _ = _dataset_with_flaky_reads(tmp_path, monkeypatch, failures=100)
    with pytest.raises(FileNotFoundError):
        dataset.load_rgb(0)
