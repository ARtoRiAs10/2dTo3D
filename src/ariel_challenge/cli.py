"""CLI: prepare (cache features) -> train -> predict a *valid* submission.

  python -m ariel_challenge.cli prepare --data-dir DATA --out-dir feats/
  python -m ariel_challenge.cli run-all --data-dir DATA --out submission.csv

DATA contains train.csv, train_star_info.csv, test_star_info.csv,
sample_submission.csv, adc_info.csv and train/, test/ (Kaggle layout). --max-train/--max-test are smoke-test only;
defaults use every planet (the notebook used head(30)/head(10)).
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from .data import STELLAR_FEATURES, PlanetFeatureExtractor, prepare_dataset


def load_meta(data_dir):
    rd = lambda f: pd.read_csv(os.path.join(data_dir, f))
    return {
        "train": rd("train.csv"),
        "train_star": rd("train_star_info.csv"),
        "test_star": rd("test_star_info.csv"),
        "sample": rd("sample_submission.csv"),
        "adc": rd("adc_info.csv"),
    }


def prepare_features(data_dir, max_train=0, max_test=0, n_components=8):
    """Fit PCA once on train planets; transform train+test. Returns
    (train_df, test_df, feature_cols, meta) with star info merged."""
    meta = load_meta(data_dir)
    train_ids = meta["train"]["planet_id"].tolist()
    test_ids = meta["sample"]["planet_id"].tolist()
    if max_train:
        train_ids = train_ids[:max_train]
    if max_test:
        test_ids = test_ids[:max_test]
    ex = PlanetFeatureExtractor(n_components=n_components).fit(
        train_ids, os.path.join(data_dir, "train"), meta["adc"])
    train_feats = ex.transform(train_ids, os.path.join(data_dir, "train"), meta["adc"])
    test_feats = ex.transform(test_ids, os.path.join(data_dir, "test"), meta["adc"])
    train_df, cols = prepare_dataset(
        meta["train"][meta["train"]["planet_id"].isin(train_ids)],
        meta["train_star"], train_feats)
    test_df, _ = prepare_dataset(
        meta["sample"][["planet_id"]], meta["test_star"], test_feats)
    return train_df, test_df, STELLAR_FEATURES + cols, meta


def train_and_predict(train_df, test_df, targets_df, feature_cols, sample,
                      epochs=30, val_frac=0.15, seed=42, log=print):
    import torch

    from .dataset import ArielDataset
    from .model import SpectrumModel
    from .submission import build_submission, validate_submission
    from .train import predict, train_model

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(train_df))
    n_val = max(1, int(len(train_df) * val_frac)) if val_frac else 0
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    tr = train_df.iloc[tr_idx]
    ds, scaler = ArielDataset.from_train(tr, feature_cols, targets_df)
    x_tr, y_tr = ds.to_torch()
    val_xy = None
    if n_val:
        vds = ArielDataset.for_inference(train_df.iloc[val_idx], feature_cols, scaler)
        from .dataset import spectrum_columns
        cols = spectrum_columns(targets_df)
        by_id = targets_df.set_index("planet_id")
        y_val = by_id.loc[train_df.iloc[val_idx]["planet_id"], cols].values.astype("float32")
        val_xy = (vds.to_torch(), torch.tensor(y_val))
    model = SpectrumModel.create(input_dim=len(feature_cols))
    model, history = train_model(model, (x_tr, y_tr), val_xy, epochs=epochs,
                                 seed=seed, log=log)
    test_ds = ArielDataset.for_inference(test_df, feature_cols, scaler)
    mu, sigma = predict(model, test_ds.to_torch())
    sub = build_submission(test_df["planet_id"].tolist(), mu, sigma)
    if len(sub) == len(sample):
        validate_submission(sub, sample)  # full run: must match sample exactly
    else:
        log(f"WARNING: partial submission {len(sub)}/{len(sample)} rows "
            "(--max-* smoke test) - NOT submittable to Kaggle")
    return sub, model, history


def main(argv=None):
    p = argparse.ArgumentParser(prog="ariel_challenge")
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare", help="extract+cache features to parquet")
    pp.add_argument("--data-dir", required=True)
    pp.add_argument("--out-dir", required=True)
    pp.add_argument("--max-train", type=int, default=0)
    pp.add_argument("--max-test", type=int, default=0)
    pp.add_argument("--n-components", type=int, default=8)
    ra = sub.add_parser("run-all", help="prepare + train + predict submission")
    ra.add_argument("--data-dir", required=True)
    ra.add_argument("--out", default="submission.csv")
    ra.add_argument("--epochs", type=int, default=30)
    ra.add_argument("--max-train", type=int, default=0)
    ra.add_argument("--max-test", type=int, default=0)
    ra.add_argument("--save-model", default="")
    args = p.parse_args(argv)
    if args.cmd == "prepare":
        train_df, test_df, cols, _ = prepare_features(
            args.data_dir, args.max_train, args.max_test, args.n_components)
        os.makedirs(args.out_dir, exist_ok=True)
        train_df.to_parquet(os.path.join(args.out_dir, "train_features.parquet"))
        test_df.to_parquet(os.path.join(args.out_dir, "test_features.parquet"))
        print(f"train {train_df.shape} test {test_df.shape} -> {args.out_dir}")
        return
    train_df, test_df, cols, meta = prepare_features(
        args.data_dir, args.max_train, args.max_test)
    submission, model, _ = train_and_predict(
        train_df, test_df, meta["train"], cols, meta["sample"], epochs=args.epochs)
    submission.to_csv(args.out, index=False)
    print(f"wrote {args.out} shape={submission.shape}")
    if args.save_model:
        import torch
        torch.save(model.state_dict(), args.save_model)


if __name__ == "__main__":
    main()
