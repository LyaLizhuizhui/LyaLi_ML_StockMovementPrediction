"""Construct the daily inputs used by the ranked logistic model."""

import numpy as np
import pandas as pd


BASE_FEATURES = [
    'return_1d', 'return_5d', 'return_10d', 'ma_ratio_5', 'ma_ratio_10',
    'volatility_5d', 'volatility_10d', 'volume_change', 'volume_ratio_5',
    'intraday_return', 'high_low_range', 'opening_gap',
]
RANK_SOURCES = ['return_5d', 'volatility_10d', 'volume_ratio_5']
RANK_FEATURES = BASE_FEATURES + [f'{column}_rank' for column in RANK_SOURCES]


def build_features(prices):
    """Calculate price and volume inputs using data through each row's session."""
    rows = prices.assign(Date=pd.to_datetime(prices['Date']))
    rows = rows.sort_values(['stock_id', 'Date']).reset_index(drop=True)
    stocks = rows.groupby('stock_id')
    for days in (1, 5, 10):
        rows[f'return_{days}d'] = stocks['Close'].pct_change(days)
    for days in (5, 10):
        average = stocks['Close'].transform(lambda close: close.rolling(days).mean())
        rows[f'ma_ratio_{days}'] = rows['Close'] / average - 1
        rows[f'volatility_{days}d'] = stocks['return_1d'].transform(
            lambda returns: returns.rolling(days).std(),
        )
    rows['volume_change'] = stocks['Volume'].pct_change()
    rows['volume_ratio_5'] = rows['Volume'] / stocks['Volume'].transform(
        lambda volume: volume.rolling(5).mean(),
    )
    rows['intraday_return'] = (rows['Close'] - rows['Open']) / rows['Open']
    rows['high_low_range'] = (rows['High'] - rows['Low']) / rows['Close']
    rows['opening_gap'] = rows['Open'] / stocks['Close'].shift(1) - 1

    # The development CSV keeps a one-day label. The training notebook builds its own horizon labels.
    next_close = stocks['Close'].shift(-1)
    rows['target'] = np.where(next_close.notna(), (next_close > rows['Close']).astype(int), np.nan)

    columns = ['Date', 'stock_id'] + BASE_FEATURES + ['target']
    volume_features = {'volume_change', 'volume_ratio_5'}
    price_features = [column for column in BASE_FEATURES if column not in volume_features]
    # Keep rows with usable price history so missing volume can be imputed downstream.
    return rows[columns].replace([np.inf, -np.inf], np.nan).dropna(subset=price_features)


def add_market_ranks(features, universe):
    # Rank among available observations in the fixed universe on the same date only.
    rank_inputs = features.loc[features.index.get_level_values('stock_id').isin(universe), RANK_SOURCES]
    ranks = rank_inputs.groupby(level='Date').rank(pct=True).add_suffix('_rank')
    return features.join(ranks)
