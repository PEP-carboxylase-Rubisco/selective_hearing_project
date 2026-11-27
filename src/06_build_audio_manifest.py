from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]
SEARCH_ROOTS = [ROOT / 'data' / 'thchs30', ROOT / 'data' / 'mandarin']
OUT = ROOT / 'data' / 'audio_manifest.csv'

def main():
    rows = []
    for root in SEARCH_ROOTS:
        if not root.exists():
            continue
        for path in sorted(root.rglob('*.wav')):
            parts = path.relative_to(root).parts
            speaker = parts[0] if len(parts) > 1 else 'unknown'
            rows.append({'path': str(path.relative_to(ROOT)), 'speaker_id': speaker, 'dataset_root': str(root.relative_to(ROOT))})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['path', 'speaker_id', 'dataset_root'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'Indexed {len(rows)} WAV files')
    print(f'Manifest: {OUT}')

if __name__ == '__main__':
    main()
