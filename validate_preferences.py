"""Validate Lesson 5's small synthetic preference dataset using only the standard library."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED = ('id', 'prompt', 'chosen', 'rejected')


def read_pairs(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing dataset: {path}')
    pairs = []
    with path.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path.name} line {line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path.name} line {line_no}: expected object')
            if any(not isinstance(row.get(k), str) or not row[k].strip() for k in REQUIRED):
                raise ValueError(f'{path.name} line {line_no}: required nonempty fields {REQUIRED}')
            if row['chosen'].strip() == row['rejected'].strip():
                raise ValueError(f'{path.name} line {line_no}: chosen and rejected are identical')
            if max(len(row[k]) for k in ('prompt','chosen','rejected')) > 2500:
                raise ValueError(f'{path.name} line {line_no}: text length unexpectedly large')
            pairs.append({k: row[k].strip() for k in REQUIRED})
    if not pairs:
        raise ValueError(f'{path.name}: empty dataset')
    return pairs


def validate(train, val):
    ids = [row['id'] for row in train + val]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate IDs across splits')
    prompts_train = [row['prompt'].casefold().strip() for row in train]
    prompts_val = [row['prompt'].casefold().strip() for row in val]
    if len(set(prompts_train)) != len(prompts_train):
        raise ValueError('Duplicate training prompts')
    if len(set(prompts_val)) != len(prompts_val):
        raise ValueError('Duplicate validation prompts')
    overlaps = set(prompts_train) & set(prompts_val)
    if overlaps:
        raise ValueError(f'Identical prompts in train and validation: {sorted(overlaps)[:3]}')
    return {'train':len(train), 'validation':len(val), 'exact_prompt_overlap':0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='preference_data/train.jsonl')
    p.add_argument('--validation', default='preference_data/validation.jsonl')
    args = p.parse_args()
    train = read_pairs(ROOT / args.train)
    val = read_pairs(ROOT / args.validation)
    summary = validate(train, val)
    out = ROOT / 'results'; out.mkdir(exist_ok=True)
    (out / 'lesson5_dataset_audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Preference dataset audit: PASS')
    print('Train pairs:', len(train), '| Validation pairs:', len(val))
    print('No exact prompt overlap across splits.')
    print('Important: automated checks cannot verify correctness, quality, or semantic overlap.')

if __name__ == '__main__':
    main()
