"""Append post-November 11 Yahoo Finance bars through the competition cutoff."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

import pandas as pd


NOVEMBER = pd.Timestamp('2026-11-11')
DECEMBER = pd.Timestamp('2026-12-09')
KEYS = ['Date', 'stock_id']


def refresh_prices(data_dir):
    now = pd.Timestamp.now(tz='Asia/Shanghai')
    if now < pd.Timestamp('2026-12-09 15:00', tz='Asia/Shanghai'):
        raise SystemExit('Run after the December 9 session closes at 15:00 China time.')

    import yfinance as yf

    destination = data_dir / 'historical_prices.csv'
    # Read old values as text so the append preserves the original frozen price strings.
    history = pd.read_csv(destination, dtype=str, keep_default_na=False)
    universe = pd.read_csv(data_dir / 'stock_universe.csv', dtype={'id': str})['id']
    symbols = {stock.replace('.SH', '.SS'): stock for stock in universe}
    frames = []
    for offset in range(0, len(symbols), 10):
        batch = list(symbols)[offset:offset + 10]
        downloaded = yf.download(
            batch, start='2026-11-12', end='2026-12-10', interval='1d',
            group_by='ticker', auto_adjust=False, actions=True, threads=False, progress=False,
        )
        for symbol in batch:
            if symbol not in downloaded.columns.get_level_values(0):
                continue
            bars = downloaded[symbol].dropna(subset=['Close']).rename_axis('Date').reset_index()
            bars['Date'] = pd.to_datetime(bars['Date']).dt.strftime('%Y-%m-%d')
            frames.append(bars.assign(stock_id=symbols[symbol]))
        sleep(2)

    if not frames:
        raise SystemExit('Yahoo Finance returned no usable bars. The local snapshot is intact.')
    new = pd.concat(frames, ignore_index=True)
    new = new.loc[new['Date'].gt(str(NOVEMBER.date())) & new['Date'].le(str(DECEMBER.date())), history.columns]
    if not new['Date'].eq(str(DECEMBER.date())).any():
        raise SystemExit('The provider has not published December 9 bars yet. Retry when available.')

    # The existing row wins for every date and stock, including on repeated runs.
    merged = pd.concat([history, new], ignore_index=True).drop_duplicates(KEYS, keep='first')
    with NamedTemporaryFile(dir=data_dir, suffix='.csv', delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        merged.to_csv(temporary_path, index=False)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)

    covered = merged.loc[merged['Date'].eq(str(DECEMBER.date())), 'stock_id']
    missing = sorted(set(universe) - set(covered))
    print(f'Retrieved at {now.isoformat()}. Added {len(merged) - len(history):,} stock-date rows.')
    print(f'December 9 coverage: {len(universe) - len(missing)}/{len(universe)} stocks.')
    if missing:
        print('Check provider coverage or suspensions for: ' + ', '.join(missing))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    refresh_prices(parser.parse_args().data_dir)
