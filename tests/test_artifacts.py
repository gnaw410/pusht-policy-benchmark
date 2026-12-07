import json
import pytest
from verify_artifacts import verify


def make_run(root,success,coverage,maximum=None):
    (root/'run.json').write_text(json.dumps({'settings':{'episodes':1}}))
    row={'seed':1,'steps':1,'select_ms':[2.0],'success':success,'max_coverage':coverage if maximum is None else maximum}
    (root/'episodes.jsonl').write_text(json.dumps(row)+'\n')
    (root/'seed_1_trajectory.json').write_text(json.dumps([{'coverage':coverage}]))


def test_threshold_is_strict(tmp_path):
    make_run(tmp_path,False,0.95)
    assert verify(tmp_path)['passed']


def test_incorrect_success_rejected(tmp_path):
    make_run(tmp_path,True,0.90)
    with pytest.raises(ValueError,match='threshold'):
        verify(tmp_path)


def test_incorrect_maximum_rejected(tmp_path):
    make_run(tmp_path,False,0.80,maximum=0.90)
    with pytest.raises(ValueError,match='coverage mismatch'):
        verify(tmp_path)
