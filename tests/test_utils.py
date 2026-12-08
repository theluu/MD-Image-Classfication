import pytest
import torch

from classifier.data import inverse_frequency_weights
from classifier.utils import available_devices, select_device


def test_auto_device_is_available():
    device = select_device("auto")
    assert str(device) in available_devices() or str(device) == "cpu"


def test_cpu_device():
    assert select_device("cpu") == torch.device("cpu")


@pytest.mark.skipif(torch.cuda.is_available(), reason="machine has CUDA")
def test_cuda_request_without_gpu_fails_clearly():
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        select_device("cuda:0")


def test_invalid_device_string():
    with pytest.raises(ValueError):
        select_device("tpu")


def test_inverse_frequency_weights():
    w = inverse_frequency_weights([100, 300])
    assert torch.allclose(w, torch.tensor([2.0, 2 / 3]))
    with pytest.raises(ValueError):
        inverse_frequency_weights([5, 0])
