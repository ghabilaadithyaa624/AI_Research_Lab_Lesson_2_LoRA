"""Standalone CPU sanity checks: no model download required."""
from pathlib import Path
from rl_utils import (score_completion, group_advantages, expected_answer,
                      load_tasks, validate_tasks, exact_correct, numeric_correct)
ROOT = Path(__file__).resolve().parent


def test():
    assert score_completion('FINAL: 42',42)==1.0
    assert score_completion('FINAL: 43',42)==0.20
    assert score_completion('42',42)==0.80
    assert score_completion('The answer is 42.',42)==0.55
    assert score_completion('The answer could be 42 or 43',42)==0.0
    assert score_completion('FINAL: 42\nother',42)==0.55 # only one integer
    assert exact_correct('FINAL: 42',42)
    assert not exact_correct('42',42)
    assert numeric_correct('The answer is 42.',42)
    assert not numeric_correct('42 or 43',42)
    assert group_advantages([1.0,1.0,1.0])==[0.,0.,0.]
    adv=group_advantages([1.,0.,.2,.8])
    assert abs(sum(adv))<1e-6
    assert adv[0]>0 and adv[1]<0
    train=load_tasks(ROOT/'rl_data/train.jsonl')
    val=load_tasks(ROOT/'rl_data/validation.jsonl')
    result=validate_tasks(train,val)
    assert result['train']==42 and result['validation']==18
    assert all(expected_answer(row)==row['expected'] for row in train+val)
    print('Lesson 6 offline unit tests: PASS (reward, advantages, dataset integrity)')

if __name__=='__main__':
    test()
