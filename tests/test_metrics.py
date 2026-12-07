import json
import pytest
from summarize import wilson_interval, summarize_run


def test_wilson_zero_has_nonzero_upper_bound():
    low, high = wilson_interval(0,30)
    assert low == pytest.approx(0, abs=1e-12)
    assert 0.10 < high < 0.12


def test_wilson_all_success_does_not_claim_certainty():
    low, high = wilson_interval(30,30)
    assert 0.88 < low < 0.90
    assert high == pytest.approx(1)


@pytest.mark.parametrize("successes,count",[(1,0),(-1,4),(5,4)])
def test_invalid_counts(successes,count):
    with pytest.raises(ValueError):
        wilson_interval(successes,count)


def test_incomplete_experiment_rejected(tmp_path):
    (tmp_path/'run.json').write_text(json.dumps({'settings':{'episodes':2}}))
    (tmp_path/'episodes.jsonl').write_text(json.dumps({'seed':1000})+'\n')
    with pytest.raises(ValueError,match='Incomplete'):
        summarize_run(tmp_path)


def test_duplicate_seeds_rejected(tmp_path):
    (tmp_path/'run.json').write_text(json.dumps({'settings':{'episodes':2}}))
    (tmp_path/'episodes.jsonl').write_text((json.dumps({'seed':1000})+'\n')*2)
    with pytest.raises(ValueError,match='Duplicate'):
        summarize_run(tmp_path)
