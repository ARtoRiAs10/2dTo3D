import numpy as np
import pandas as pd
import pytest

from ariel_challenge.calibration import (
    INSTRUMENTS,
    apply_calibration,
    calibration_dir,
    load_calibration_data,
)
from ariel_challenge.data import STELLAR_FEATURES, PlanetFeatureExtractor
from ariel_challenge.dataset import ArielDataset
from ariel_challenge.submission import build_submission, validate_submission

rng = np.random.default_rng(0)


def write_planet(root, pid, split, frames=24):
    d = root / split / str(pid)
    d.mkdir(parents=True, exist_ok=True)
    for instr, spec in INSTRUMENTS.items():
        n = frames * spec.rows * spec.cols
        pd.DataFrame(rng.integers(0, 500, size=n, dtype=np.uint16)).to_parquet(
            d / f"{instr}_signal_0.parquet", index=False)
        cal = d / f"{instr}_calibration_0"
        cal.mkdir(exist_ok=True)
        pd.DataFrame(np.full(spec.shape, 10.0)).to_parquet(cal / "dark.parquet", index=False)
        pd.DataFrame(np.ones(spec.shape)).to_parquet(cal / "flat.parquet", index=False)
        dead = np.zeros(spec.shape, dtype=bool); dead[0, 0] = True
        pd.DataFrame(dead).to_parquet(cal / "dead.parquet", index=False)


def make_dataset(tmp_path, n_train=6, n_test=3):
    root = tmp_path / "data"
    train_ids, test_ids = list(range(100, 100 + n_train)), list(range(200, 200 + n_test))
    for pid in train_ids: write_planet(root, pid, "train")
    for pid in test_ids: write_planet(root, pid, "test")
    cols = [f"mu_{i}" for i in range(283)]
    sig = [f"sigma_{i}" for i in range(283)]
    pd.DataFrame({"planet_id": train_ids, **{c: rng.normal(size=n_train) for c in cols}}).to_csv(root / "train.csv", index=False)
    star = lambda ids: pd.DataFrame({"planet_id": ids, **{c: rng.normal(size=len(ids)) for c in STELLAR_FEATURES}})
    star(train_ids).to_csv(root / "train_star_info.csv", index=False)
    star(test_ids).to_csv(root / "test_star_info.csv", index=False)
    pd.DataFrame({"planet_id": test_ids, **{c: rng.normal(size=n_test) for c in cols + sig}}).to_csv(root / "sample_submission.csv", index=False)
    pd.DataFrame([{f"{i}_adc_gain": 2.0 for i in INSTRUMENTS} | {f"{i}_adc_offset": 1.0 for i in INSTRUMENTS}]).to_csv(root / "adc_info.csv", index=False)
    return root, train_ids, test_ids


def test_calibration_dir_uses_obs_suffix(tmp_path):
    make_dataset(tmp_path, n_train=1, n_test=1)
    d = calibration_dir(tmp_path / "data" / "train", 100, "FGS1", 0)
    assert d.endswith("FGS1_calibration_0")


def test_calibration_actually_loads(tmp_path):
    make_dataset(tmp_path, n_train=1, n_test=1)
    cal = load_calibration_data(100, "AIRS-CH0", tmp_path / "data" / "train")
    assert cal["dark"][0, 0] == pytest.approx(10.0)  # not the all-zero default
    assert cal["dead"][0, 0] and not cal["dead"][0, 1]


def test_apply_calibration():
    sig = np.ones((2, 2, 2), dtype=np.float32) * 10
    cal = {"dark": np.full((2, 2), 2.0, np.float32),
           "flat": np.full((2, 2), 4.0, np.float32),
           "dead": np.array([[True, False], [False, False]])}
    out = apply_calibration(sig, cal)
    assert out[0, 0, 0] == 0 and out[0, 0, 1] == pytest.approx(2.0)


def test_feature_extractor_fit_once(tmp_path):
    root, train_ids, test_ids = make_dataset(tmp_path)
    adc = pd.read_csv(root / "adc_info.csv")
    ex = PlanetFeatureExtractor(n_components=2).fit(train_ids, root / "train", adc)
    feats = ex.transform(test_ids, root / "test", adc)
    assert list(feats["planet_id"]) == test_ids
    assert feats.shape[1] == 1 + 2 * 2 * 2  # planet + instrs*stats(mean,std) but capped? cols below
    assert len(ex.feature_cols) == 8


def test_scaler_fitted_on_train_only():
    cols = ["a", "b"]
    train = pd.DataFrame({"planet_id": [1, 2], "a": [0.0, 2.0], "b": [10.0, 20.0]})
    _ds, scaler = ArielDataset.from_train(train, cols)
    assert scaler.mean_.tolist() == [1.0, 15.0]
    test = pd.DataFrame({"planet_id": [3], "a": [100.0], "b": [100.0]})
    inf = ArielDataset.for_inference(test, cols, scaler)
    assert inf.features[0, 0] == pytest.approx(99.0)  # (100-1)/1, train scaler


def test_submission_validation():
    sample = pd.DataFrame({"planet_id": [7, 8],
                           **{f"mu_{i}": 0.0 for i in range(283)},
                           **{f"sigma_{i}": 1.0 for i in range(283)}})
    ok = build_submission([7, 8], np.zeros((2, 283)), np.ones((2, 283)))
    validate_submission(ok, sample)
    one_row = build_submission([7], np.zeros((1, 283)), np.ones((1, 283)))
    with pytest.raises(ValueError):  # the original notebook's (1, 567) bug
        validate_submission(one_row, sample)
    clipped = build_submission([7, 8], np.zeros((2, 283)), np.full((2, 283), -1.0))
    assert (clipped[[c for c in clipped.columns if c.startswith("sigma_")]].values > 0).all()


def test_model_and_loss_shapes():
    torch = pytest.importorskip("torch")
    from ariel_challenge.model import SpectrumModel, gaussian_nll
    m = SpectrumModel.create(input_dim=10)
    x, y = torch.randn(3, 10), torch.randn(3, 283)
    mu, logvar = m(x)
    assert mu.shape == logvar.shape == (3, 283)
    loss = gaussian_nll(y, mu, logvar + 100)  # clamped: must stay finite
    assert torch.isfinite(loss)


def test_cli_end_to_end(tmp_path):
    from ariel_challenge.cli import prepare_features, train_and_predict
    root, _, test_ids = make_dataset(tmp_path)
    train_df, test_df, cols, meta = prepare_features(root, n_components=2)
    assert len(test_df) == len(test_ids)  # ALL test planets, not head(10)
    assert all(c in train_df.columns for c in cols)
    sub, _, hist = train_and_predict(
        train_df, test_df, meta["train"], cols, meta["sample"], epochs=1, log=lambda *a: None)
    assert sub.shape == (len(test_ids), 567)
    assert hist and hist[0]["train_nll"] == hist[0]["train_nll"]  # finite
