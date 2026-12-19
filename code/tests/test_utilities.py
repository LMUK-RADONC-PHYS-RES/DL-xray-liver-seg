import numpy as np
import pytest
import SimpleITK as sitk
import torch
from utilities import list_images, read_image, record_torch_events, write_label


def _write(path, arr, spacing):
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    sitk.WriteImage(img, str(path))
    return img


def test_read_image_squeezes_singleton_slice(tmp_path):
    arr = np.arange(12, dtype=np.float32).reshape(1, 3, 4)
    _write(tmp_path / "a.mha", arr, (0.5, 0.5, 1.0))
    out, _ = read_image(tmp_path / "a.mha")
    assert out.shape == (3, 4) and out.dtype == np.float32 and np.array_equal(out, arr[0])


def test_read_image_keeps_float64_and_casts_other_dtypes_to_float32(tmp_path):
    _write(tmp_path / "d.mha", np.ones((1, 3, 4), np.float64), (1, 1, 1))
    _write(tmp_path / "i.mha", np.ones((1, 3, 4), np.int16), (1, 1, 1))
    assert read_image(tmp_path / "d.mha")[0].dtype == np.float64
    assert read_image(tmp_path / "i.mha")[0].dtype == np.float32


def test_read_image_rejects_volumes(tmp_path):
    _write(tmp_path / "v.mha", np.zeros((2, 3, 4), np.float32), (1, 1, 1))
    with pytest.raises(ValueError):
        read_image(tmp_path / "v.mha")


def test_list_images_sorted_and_filtered(tmp_path):
    for n in ["Phase-10.mha", "Phase-00.mha", "notes.txt"]:
        (tmp_path / n).write_bytes(b"x")
    assert [p.split("/")[-1] for p in list_images(tmp_path)] == ["Phase-00.mha", "Phase-10.mha"]


def test_write_label_keeps_header(tmp_path):
    ref = _write(tmp_path / "f.mha", np.zeros((1, 3, 4), np.float32), (0.3, 0.3, 1.0))
    lab = np.zeros((3, 4), bool)
    lab[1, 2] = True
    write_label(lab, ref, tmp_path / "l.mha")
    back = sitk.ReadImage(str(tmp_path / "l.mha"))
    assert back.GetSpacing() == ref.GetSpacing() and sitk.GetArrayFromImage(back).sum() == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA events")
def test_record_torch_events_runs_3_warmup_and_10_timed():
    calls = []

    @record_torch_events
    def f(x):
        calls.append(x)
        return torch.ones(4, device="cuda") * x

    assert f(2).sum().item() == 8 and len(calls) == 13
    assert len(f.exec_time_history) == 10 and f.mean_exec_time > 0
