"""Dataset quality checks for the existing Lesson 2 train/validation and new Lesson 4 test.

Uses Python's standard library only. This is a heuristic audit, not a guarantee
against semantic leakage or exposure of private data.
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EMAIL = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b')
AADHAAR_LIKE = re.compile(r'(?<!\d)(?:\d[ -]?){11}\d(?!\d)')
TOKEN_LIKE = re.compile(r'(?i)(?:api[_-]?key|secret|access[_-]?token)\s*[:=]\s*[\'\"]?\S{14,}')


def normalize(text):
    return ' '.join(re.findall(r'\w+', text.lower(), flags=re.UNICODE))


def load(path, split, errors, warnings):
    if not path.is_file():
        errors.append(f'Missing {split} file: {path}')
        return [], None
    records = []
    try:
        raw_bytes = path.read_bytes()
        raw_text = raw_bytes.decode('utf-8')
    except (OSError, UnicodeError) as exc:
        errors.append(f'Cannot read {split}: {exc.__class__.__name__}')
        return [], None
    digest = hashlib.sha256(raw_bytes).hexdigest()
    for line_no, line in enumerate(raw_text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            errors.append(f'{split} line {line_no}: invalid JSON')
            continue
        if not isinstance(row, dict):
            errors.append(f'{split} line {line_no}: expected JSON object')
            continue
        if any(not isinstance(row.get(key), str) or not row[key].strip()
               for key in ('instruction', 'response')):
            errors.append(f'{split} line {line_no}: missing/empty instruction or response')
            continue
        inst, response = row['instruction'].strip(), row['response'].strip()
        if len(inst) < 12 or len(response) < 20:
            warnings.append(f'{split} line {line_no}: very short prompt or reference')
        if len(inst) > 1200 or len(response) > 2500:
            warnings.append(f'{split} line {line_no}: long example; check context truncation')
        if EMAIL.search(inst + ' ' + response) or AADHAAR_LIKE.search(inst + ' ' + response) or TOKEN_LIKE.search(inst + ' ' + response):
            warnings.append(f'{split} line {line_no}: potential personal information/secret; review before use')
        if 'id' in row and not isinstance(row['id'], str):
            warnings.append(f'{split} line {line_no}: record ID should be a string')
        records.append({'split':split,'line':line_no,'id':row.get('id',f'{split}:{line_no}'),
                        'instruction':inst,'response':response,'category':row.get('category','uncategorized'),
                        'normalized':normalize(inst)})
    if not records:
        errors.append(f'{split} has no usable records')
    return records, digest


def audit(train_path, val_path, test_path, threshold):
    errors, warnings = [], []
    splits = {}
    hashes = {}
    for name, path in [('train',train_path),('validation',val_path),('test',test_path)]:
        splits[name], hashes[name] = load(path, name, errors, warnings)
    joined = [x for group in splits.values() for x in group]

    seen = defaultdict(list)
    for row in joined:
        seen[row['normalized']].append(row)
    for key, occurrences in seen.items():
        if len(occurrences) <= 1:
            continue
        labels = ', '.join(f'{x["split"]}:{x["line"]}' for x in occurrences)
        errors.append(f'Duplicate normalized instruction at {labels}')

    # Near-duplicate detection is a heuristic and should be reviewed by a person.
    candidates = [(a,b) for i,a in enumerate(joined) for b in joined[i+1:]
                  if a['split'] != b['split'] and a['normalized'] != b['normalized']]
    scored = []
    for a,b in candidates:
        if len(a['normalized']) < 30 or len(b['normalized']) < 30:
            continue
        similarity = SequenceMatcher(None, a['normalized'], b['normalized']).ratio()
        if similarity >= threshold:
            scored.append((similarity, a,b))
    for sim,a,b in sorted(scored, key=lambda x:x[0], reverse=True)[:30]:
        warnings.append(f'Potential similar instructions ({sim:.2f}): {a["split"]}:{a["line"]} vs {b["split"]}:{b["line"]}')
    if len(scored)>30:
        warnings.append(f'... plus {len(scored)-30} additional near-duplicate candidates')

    split_stats = {name:{'examples':len(rows),'categories':dict(Counter(x['category'] for x in rows)),
                         'sha256':hashes[name]} for name,rows in splits.items()}
    return {'status':'FAIL' if errors else 'PASS', 'splits':split_stats,
            'errors':errors, 'warnings':warnings,
            'limitations':['Normalized-string overlap does not detect semantic paraphrases.',
                           'A generated test set requires human review and does not imply independence from base-model pretraining.',
                           'PII/secret pattern matching is incomplete.']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,default=ROOT/'data/train.jsonl')
    p.add_argument('--validation',type=Path,default=ROOT/'data/validation.jsonl')
    p.add_argument('--test',type=Path,default=ROOT/'data/test.jsonl')
    p.add_argument('--near-threshold',type=float,default=.88)
    args=p.parse_args()
    if not .5<=args.near_threshold<=1:
        p.error('--near-threshold must be between 0.5 and 1.0')
    report=audit(args.train,args.validation,args.test,args.near_threshold)
    dst=ROOT/'results/lesson4_dataset_audit.json'
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Dataset audit:',report['status'])
    for name,stats in report['splits'].items():
        print(f'  {name}: {stats["examples"]} examples; {stats["categories"]}')
    for item in report['errors']:
        print('ERROR:',item)
    for item in report['warnings'][:20]:
        print('REVIEW:',item)
    if len(report['warnings'])>20:
        print(f'... {len(report["warnings"])-20} additional warnings in JSON report')
    print('Saved:',dst)
    if report['errors']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
