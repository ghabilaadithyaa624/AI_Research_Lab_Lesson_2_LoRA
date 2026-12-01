"""Run before training: simple structural and arithmetic dataset checks."""
from pathlib import Path
from rl_utils import load_tasks, validate_tasks

ROOT = Path(__file__).resolve().parent

if __name__ == '__main__':
    metrics = validate_tasks(load_tasks(ROOT / 'rl_data/train.jsonl'),
                             load_tasks(ROOT / 'rl_data/validation.jsonl'))
    print('Lesson 6 dataset audit: PASS')
    for name, value in metrics.items():
        print(f'  {name}: {value}')
    print('Validation tasks must not be used to fit or select model hyperparameters.')
