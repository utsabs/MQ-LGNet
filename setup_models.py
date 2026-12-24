import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
MODELS = {
    'E02_ResNet18': ('ResNet18', 'global'),
    'E03_MobileNetV3_Large': ('MobileNetV3-Large', 'global'),
    'E04_EfficientNet_B0': ('EfficientNet-B0', 'global'),
    'E05_DenseNet121': ('DenseNet121', 'global'),
    'E11_MQLGNet': ('MQ-LGNet', 'quality_adaptive'),
    'E11A_Fixed_Fusion': ('Fixed fusion', 'fixed'),
    'E11B_Adaptive_Fusion': ('Adaptive fusion', 'adaptive'),
}

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description='Copy and verify the frozen research checkpoints.')
    parser.add_argument('--research-root', type=Path, default=ROOT.parent / 'FYDP V3.2')
    args = parser.parse_args()
    research = args.research_root.resolve()
    manifest = research / 'final_test_evaluation/config/frozen_checkpoint_manifest.csv'
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        rows = {r['Experiment']: r for r in csv.DictReader(f)}
    registry = {}
    # Verify every original before copying any file.
    for exp, (name, mode) in MODELS.items():
        row = rows[exp]
        source = research / row['Relative_Path']
        if not source.is_file() or sha256(source).lower() != row['SHA256'].lower():
            raise RuntimeError(f'Checkpoint missing or hash mismatch: {exp}')
    (ROOT / 'models').mkdir(exist_ok=True)
    for exp, (name, mode) in MODELS.items():
        row = rows[exp]
        source = research / row['Relative_Path']
        dest = ROOT / 'models' / (exp + '.pth')
        shutil.copy2(source, dest)
        if sha256(dest).lower() != row['SHA256'].lower():
            raise RuntimeError(f'Copied checkpoint hash mismatch: {exp}')
        registry[exp] = {'name': name, 'mode': mode, 'file': dest.relative_to(ROOT).as_posix(), 'sha256': row['SHA256'].lower()}
        print(f'{exp}: verified ({dest.stat().st_size / 1024**2:.2f} MiB)')
    (ROOT / 'model_config.json').write_text(json.dumps(registry, indent=2), encoding='utf-8')
    print('All seven checkpoints copied and verified. Original research files unchanged.')

if __name__ == '__main__':
    main()
