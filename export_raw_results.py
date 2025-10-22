import os
import csv
import json
import argparse
from datetime import datetime


def iter_result_files(results_dir: str):
    for root, _dirs, files in os.walk(results_dir):
        for f in files:
            if f.endswith('.json'):
                yield os.path.join(root, f)


def main():
    parser = argparse.ArgumentParser(description='Export every JSON result (with exact nested content) to a flat CSV for external analysis.')
    parser.add_argument('--results-dir', default=os.path.join(os.path.dirname(__file__), '..', 'results'), help='Path to results directory')
    parser.add_argument('--out', default=None, help='Output CSV path (defaults to results/analysis/raw_results_flat.csv)')
    args = parser.parse_args()

    results_dir = os.path.abspath(args.results_dir)
    out_dir = os.path.join(results_dir, 'analysis')
    os.makedirs(out_dir, exist_ok=True)
    out_csv = args.out or os.path.join(out_dir, 'raw_results_flat.csv')

    fieldnames = [
        'file_path', 'file_name', 'file_timestamp', 'top_algorithm',
        'environment_json',
        'entry_algorithm', 'entry_type', 'entry_size',
        'validation_success', 'speedup',
        'wasmTimes_json', 'jsTimes_json',
        'wasmMemory_json', 'jsMemory_json',
        'wasmStats_json', 'jsStats_json',
        'wasmMemoryStats_json', 'jsMemoryStats_json',
        'memoryDetails_json',
        'full_entry_json'
    ]

    rows = []
    for path in iter_result_files(results_dir):
        try:
            with open(path, 'r', encoding='utf-8') as fh:
                doc = json.load(fh)
        except Exception:
            continue

        file_name = os.path.basename(path)
        file_ts = doc.get('timestamp')
        top_algo = doc.get('algorithm')
        env_json = json.dumps(doc.get('environment', {}), ensure_ascii=False)

        results = doc.get('results', [])
        if not results:
            # still emit a row with metadata only (no entry)
            rows.append({
                'file_path': path,
                'file_name': file_name,
                'file_timestamp': file_ts,
                'top_algorithm': top_algo,
                'environment_json': env_json,
                'entry_algorithm': None,
                'entry_type': None,
                'entry_size': None,
                'validation_success': None,
                'speedup': None,
                'wasmTimes_json': None,
                'jsTimes_json': None,
                'wasmMemory_json': None,
                'jsMemory_json': None,
                'wasmStats_json': None,
                'jsStats_json': None,
                'wasmMemoryStats_json': None,
                'jsMemoryStats_json': None,
                'memoryDetails_json': None,
                'full_entry_json': None,
            })
            continue

        for entry in results:
            rows.append({
                'file_path': path,
                'file_name': file_name,
                'file_timestamp': file_ts,
                'top_algorithm': top_algo,
                'environment_json': env_json,
                'entry_algorithm': entry.get('algorithm'),
                'entry_type': entry.get('type'),
                'entry_size': entry.get('size'),
                'validation_success': entry.get('validationResults', {}).get('success'),
                'speedup': entry.get('speedup'),
                'wasmTimes_json': json.dumps(entry.get('wasmTimes'), ensure_ascii=False),
                'jsTimes_json': json.dumps(entry.get('jsTimes'), ensure_ascii=False),
                'wasmMemory_json': json.dumps(entry.get('wasmMemory'), ensure_ascii=False),
                'jsMemory_json': json.dumps(entry.get('jsMemory'), ensure_ascii=False),
                'wasmStats_json': json.dumps(entry.get('wasmStats'), ensure_ascii=False),
                'jsStats_json': json.dumps(entry.get('jsStats'), ensure_ascii=False),
                'wasmMemoryStats_json': json.dumps(entry.get('wasmMemoryStats'), ensure_ascii=False),
                'jsMemoryStats_json': json.dumps(entry.get('jsMemoryStats'), ensure_ascii=False),
                'memoryDetails_json': json.dumps(entry.get('memoryDetails'), ensure_ascii=False),
                'full_entry_json': json.dumps(entry, ensure_ascii=False),
            })

    with open(out_csv, 'w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f'Exported {len(rows)} rows to {out_csv}')


if __name__ == '__main__':
    main()


