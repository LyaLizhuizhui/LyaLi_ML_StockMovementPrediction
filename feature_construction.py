"""Construct the daily stock and industry-peer inputs for the forecasting models."""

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


INDUSTRY_PEER_FEATURES = ['peer_return_1d', 'peer_up_share', 'return_5d_vs_peers']


def load_industry_snapshot(path, universe, cutoff, *, timestamp_column='retrieved_at', allow_missing=False):
    # Check the timestamp for each supplied classification against the forecast cutoff.
    mapping = pd.read_csv(path, dtype=str).set_index('stock_id', verify_integrity=True)
    mapping = mapping.reindex(universe)
    labeled = mapping[['sector', 'industry']].notna().any(axis=1)
    complete = mapping[['sector', 'industry']].notna().all(axis=1)
    if not labeled.any() or (labeled & ~complete).any() or (not allow_missing and not complete.all()):
        raise ValueError('Expected both sector and industry for each stock with an assignment.')
    retrieved = pd.to_datetime(mapping.loc[labeled, timestamp_column], utc=True, errors='coerce')
    if retrieved.isna().any() or retrieved.gt(cutoff).any():
        raise ValueError(f'Industry labels must have been available by {cutoff}.')
    return mapping


def _industry_peer_mean(rows, column):
    values = rows[column]
    industry = rows.groupby(['Date', 'sector', 'industry'])[column]
    sector = rows.groupby(['Date', 'sector'])[column]

    # Subtract the stock's own observation from group totals and counts.
    own_present = values.notna().astype(int)
    own_value = values.fillna(0)
    industry_count = industry.transform('count').sub(own_present)
    sector_count = sector.transform('count').sub(own_present)
    industry_mean = industry.transform('sum').sub(own_value).div(industry_count.where(industry_count.ge(2)))
    sector_mean = sector.transform('sum').sub(own_value).div(sector_count.where(sector_count.ge(2)))
    return industry_mean.fillna(sector_mean)


def add_industry_peer_features(features, prices, sessions, mapping):
    valid = prices['Close'].gt(0) & prices['Volume'].gt(0)
    closes = prices.assign(Close=prices['Close'].where(valid)).pivot(
        index='Date', columns='stock_id', values='Close',
    ).reindex(sessions)
    actions = prices.assign(action=prices['Dividends'].ne(0) | prices['Stock Splits'].ne(0)).pivot(
        index='Date', columns='stock_id', values='action',
    ).reindex_like(closes)
    # Use exchange sessions and require five consecutive usable, action-free returns for the five-day feature.
    returns_1d = closes.pct_change(fill_method=None).where(actions.eq(False))
    returns_5d = closes.pct_change(5, fill_method=None).where(returns_1d.rolling(5).count().eq(5))
    rows = pd.DataFrame({
        name: returns.rename_axis(index='Date', columns='stock_id').stack(future_stack=True)
        for name, returns in {'r1': returns_1d, 'r5': returns_5d}.items()
    }).replace([np.inf, -np.inf], np.nan).join(mapping[['sector', 'industry']], on='stock_id')
    rows['up'] = rows['r1'].gt(0).astype(float).where(rows['r1'].notna())
    rows['peer_return_1d'] = _industry_peer_mean(rows, 'r1')
    rows['peer_up_share'] = _industry_peer_mean(rows, 'up')
    rows['return_5d_vs_peers'] = rows['r5'].sub(_industry_peer_mean(rows, 'r5'))
    return features.join(rows[INDUSTRY_PEER_FEATURES], validate='one_to_one')
