import os
import sys

import pytest

pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))


def test_trainer_example_runs_offline_and_writes_audit(tmp_path):
    import trainer_audit

    cb = trainer_audit.main(["--tiny", "--epochs", "2", "--audit-every", "3", "--out", str(tmp_path)])
    assert (tmp_path / "audit.json").exists()
    assert cb.last.n_facts == 7 and len(cb.history) >= 2
