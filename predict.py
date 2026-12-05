"""Reproduce submission labels from frozen inputs and fitted models."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits


def read_ids(path):
    return pd.read_csv(path, usecols=['id'], dtype={'id': str})['id']


def predict_submission(data_dir, model_dir, test_file):
    ids = read_ids(test_file)
    # The grader supplies December IDs. Bundle the November IDs to reproduce both splits.
    validation_file = data_dir / 'valid.csv'
    if validation_file.is_file():
        ids = pd.concat([read_ids(validation_file), ids], ignore_index=True)
    if ids.empty or ids.isna().any() or not ids.is_unique:
        raise ValueError('Expected a nonempty set of unique stock-date IDs.')

    rows = ids.to_frame()
    rows[['stock_id', 'target_date']] = ids.str.rsplit('_', n=1, expand=True)
    snapshots = pd.read_csv(
        data_dir / 'features.csv', dtype={'cutoff': str, 'stock_id': str},
        float_precision='round_trip',
    ).set_index(['cutoff', 'stock_id'], verify_integrity=True)
    manifest = json.loads((model_dir / 'manifest.json').read_text(encoding='utf-8'))

    batches = []
    with threadpool_limits(limits=1):
        for target_date, requested in rows.groupby('target_date', sort=False, dropna=False):
            if target_date not in manifest:
                raise ValueError(f'No fitted model for target date {target_date}.')
            config = manifest[target_date]
            snapshot = snapshots.xs(config['cutoff'], level='cutoff')
            model = joblib.load(model_dir / config['model'])
            inputs = snapshot.loc[requested['stock_id'], model.feature_names_in_]
            up = list(model.classes_).index(1)
            scores = model.predict_proba(inputs)[:, up]
            # A score exactly at the cutoff is class 0, matching logistic predict at 0.50.
            batches.append(requested[['id']].assign(prediction=(scores > config['threshold']).astype(int)))

    return pd.concat(batches).sort_index().reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--test-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    submission = predict_submission(args.data_dir, args.model_dir, args.test_file)
    submission.to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
