"""Small dependency-free helpers for Lesson 6: verifiable math rewards.

This project teaches single-update, on-policy, group-relative policy gradients.
It deliberately avoids claiming the full features of a production GRPO trainer.
"""
import json
import math
import re
from pathlib import Path

EXACT = re.compile(r"FINAL:\s*(-?\d+)", re.IGNORECASE)
BARE = re.compile(r"-?\d+")
INTEGER_ANYWHERE = re.compile(r"(?<!\w)-?\d+(?!\w)")
OPERATIONS = {'add': '+', 'subtract': '-', 'multiply': '*'}


def expected_answer(row):
    a, b = row['a'], row['b']
    if row['operation'] == 'add':
        return a + b
    if row['operation'] == 'subtract':
        return a - b
    if row['operation'] == 'multiply':
        return a * b
    raise ValueError(f"Unrecognized operation: {row['operation']}")


def load_tasks(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open('r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def score_completion(text, expected):
    """Deterministic 0..1 reward prioritizing correct and concise answers.

    - exact 'FINAL: 42' -> 1 if correct; 0.20 if wrong
    - bare '42' -> 0.80 if correct; 0 if wrong
    - wordy response with exactly one integer -> 0.55 if correct, 0 otherwise
    - all other outputs -> 0.0

    The weak reward for correct format with a wrong answer is intentional.
    It is *not* a measure of factuality or general alignment.
    """
    value = text.strip()
    match = EXACT.fullmatch(value)
    if match:
        return 1.0 if int(match.group(1)) == expected else 0.20
    match = BARE.fullmatch(value)
    if match:
        return 0.80 if int(match.group(0)) == expected else 0.0
    numbers = INTEGER_ANYWHERE.findall(value)
    if len(numbers) == 1 and int(numbers[0]) == expected:
        return 0.55
    return 0.0


def exact_correct(text, expected):
    match = EXACT.fullmatch(text.strip())
    return bool(match and int(match.group(1)) == expected)


def numeric_correct(text, expected):
    """True if just one number is present and is correct (regardless of format)."""
    numbers = INTEGER_ANYWHERE.findall(text.strip())
    return len(numbers) == 1 and int(numbers[0]) == expected


def group_advantages(rewards, epsilon=1e-6):
    """Population-std-normalized advantages. Equal rewards => zero gradient."""
    if len(rewards) < 2:
        raise ValueError('Need >=2 completions per group')
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r-mean)**2 for r in rewards) / len(rewards))
    if std < epsilon:
        return [0.0] * len(rewards)
    return [(r - mean) / (std + epsilon) for r in rewards]


def validate_tasks(train, validation):
    """Raise ValueError for malformed problems or exact arithmetic overlap."""
    ids = set()
    keys_by_split = {}
    for split, rows in [('train', train), ('validation', validation)]:
        if not rows:
            raise ValueError(f'{split} is empty')
        keys = set()
        for row in rows:
            required = {'id', 'prompt', 'operation', 'a', 'b', 'expected'}
            if not isinstance(row, dict) or not required.issubset(row):
                raise ValueError(f'Missing required fields in {split}: {row}')
            if not isinstance(row['id'], str) or not row['id'].strip():
                raise ValueError('Missing id')
            if row['id'] in ids:
                raise ValueError('Duplicate ID: ' + row['id'])
            ids.add(row['id'])
            if row['operation'] not in OPERATIONS:
                raise ValueError(f"Invalid operation: {row['operation']}")
            for field in ('a','b','expected'):
                if type(row[field]) is not int:
                    raise ValueError(f'{row["id"]} {field} must be an integer')
            if expected_answer(row) != row['expected']:
                raise ValueError(f'{row["id"]} invalid answer')
            if not isinstance(row['prompt'], str) or len(row['prompt']) < 10:
                raise ValueError(f'{row["id"]} invalid prompt')
            a, b = row['a'], row['b']
            if row['operation'] in ('add','multiply'):
                a, b = sorted((a, b))
            key = (row['operation'], a, b)
            if key in keys:
                raise ValueError(f'Duplicate arithmetic question in {split}: {key}')
            keys.add(key)
            # This also guards against mismatched prompt and calculation metadata.
            equation = f"{row['a']} {OPERATIONS[row['operation']]} {row['b']}"
            if equation not in row['prompt']:
                raise ValueError(f'{row["id"]} prompt missing equation {equation!r}')
        keys_by_split[split] = keys
    overlap = keys_by_split['train'] & keys_by_split['validation']
    if overlap:
        raise ValueError(f'Arithmetic leakage across splits: {sorted(overlap)[:3]}')
    return {'train':len(train),'validation':len(validation),
            'train_operations': {name:sum(r['operation']==name for r in train) for name in OPERATIONS},
            'validation_operations': {name:sum(r['operation']==name for r in validation) for name in OPERATIONS}}
