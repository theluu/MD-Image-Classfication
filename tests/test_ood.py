import numpy as np
import pytest
import torch

from classifier.models import MODEL_REGISTRY, build_model
from classifier.ood import MahalanobisOOD, features_and_logits, head_layer, ledoit_wolf


@pytest.mark.parametrize("n,p", [(500, 20), (300, 64), (80, 120)])
def test_ledoit_wolf_matches_sklearn(n, p):
    sk = pytest.importorskip("sklearn.covariance")
    rng = np.random.default_rng(n)
    x = rng.normal(size=(n, p)) @ rng.normal(size=(p, p)) * 0.3 + 2.0
    mean, cov, shrink = ledoit_wolf(x)
    ref = sk.LedoitWolf().fit(x)
    assert shrink == pytest.approx(ref.shrinkage_)
    assert np.allclose(cov, ref.covariance_)
    assert np.allclose(mean, ref.location_)


def test_detector_threshold_and_scores():
    rng = np.random.default_rng(0)
    train, val = rng.normal(size=(2000, 8)), rng.normal(size=(500, 8))
    det = MahalanobisOOD.fit(train, val, percentile=99)
    assert np.mean(det.score(val) <= det.threshold) == pytest.approx(0.99, abs=0.005)
    far = rng.normal(size=(50, 8)) + 6.0
    assert det.is_ood(far).all()
    assert not det.is_ood(np.zeros((1, 8))).any()


def test_state_dict_roundtrip():
    rng = np.random.default_rng(1)
    det = MahalanobisOOD.fit(rng.normal(size=(300, 5)), rng.normal(size=(100, 5)))
    state = det.state_dict()
    assert state["mean"].dtype == torch.float32  # float64 cannot live on Apple MPS
    det2 = MahalanobisOOD.from_state_dict(state)
    x = rng.normal(size=(10, 5))
    assert np.allclose(det.score(x), det2.score(x), rtol=1e-5)
    assert det2.threshold == det.threshold


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_features_match_head_input(name):
    kwargs = {"pretrained": False} if name == "resnet18" else {}
    model = build_model(name, 3, **kwargs).eval()
    x = torch.randn(2, 3, 64, 64)
    feats, logits = features_and_logits(model, x)
    assert feats.shape == (2, head_layer(model).in_features)
    assert torch.allclose(head_layer(model)(feats), logits, atol=1e-5)
