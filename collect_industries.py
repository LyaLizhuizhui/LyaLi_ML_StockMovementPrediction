"""Save Yahoo Finance company classifications for the competition universe."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

import pandas as pd
import yfinance as yf


COLUMNS = ['stock_id', 'yahoo_symbol', 'sector', 'industry', 'retrieved_at', 'status']
CHINA_TIME = timezone(timedelta(hours=8))


def fetch_profile(stock_id):
    symbol = stock_id.replace('.SH', '.SS')
    row = dict.fromkeys(COLUMNS, '')
    row.update(stock_id=stock_id, yahoo_symbol=symbol)
    try:
        profile = yf.Ticker(symbol).get_info()
        row['sector'] = profile.get('sector') or ''
        row['industry'] = profile.get('industry') or ''
        row['status'] = 'ok' if row['sector'] and row['industry'] else 'missing_label'
    except yf.exceptions.YFRateLimitError:
        row['status'] = 'rate_limited'
    except Exception as error:
        row['status'] = f'error:{type(error).__name__}'
    row['retrieved_at'] = datetime.now(CHINA_TIME).isoformat(timespec='seconds')
    return row


def save_snapshot(path, universe, rows):
    # Publish a complete, ordered CSV after each batch so a rerun can resume.
    snapshot = pd.DataFrame(rows.values(), columns=COLUMNS).set_index('stock_id')
    snapshot = snapshot.reindex(universe)
    with NamedTemporaryFile(dir=path.parent, suffix='.csv', delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        snapshot.to_csv(temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def collect_industries(data_dir):
    universe = pd.read_csv(data_dir / 'stock_universe.csv', dtype={'id': str})['id']
    universe = pd.Index(universe, name='stock_id')
    if universe.empty or universe.hasnans or not universe.is_unique:
        raise ValueError('Expected unique, nonempty stock IDs.')

    output = data_dir / 'stock_industry_yahoo.csv'
    rows = {}
    if output.exists():
        saved = pd.read_csv(output, dtype=str, keep_default_na=False)
        rows = saved.set_index('stock_id', drop=False, verify_integrity=True).to_dict('index')
    pending = [stock_id for stock_id in universe if rows.get(stock_id, {}).get('status') != 'ok']

    with ThreadPoolExecutor(max_workers=4) as executor:
        for start in range(0, len(pending), 20):
            batch = pending[start:start + 20]
            for row in executor.map(fetch_profile, batch):
                rows[row['stock_id']] = row
            save_snapshot(output, universe, rows)
            covered = sum(rows.get(stock_id, {}).get('status') == 'ok' for stock_id in universe)
            print(f'{covered}/{len(universe)} complete profiles saved to {output}', flush=True)
            if any(rows[stock_id]['status'] == 'rate_limited' for stock_id in batch):
                print('Yahoo rate limited this batch. Waiting before the next batch.', flush=True)
                sleep(30)
            elif start + len(batch) < len(pending):
                sleep(2)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    collect_industries(parser.parse_args().data_dir)
