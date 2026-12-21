"""
The patience default, written in the evaluation and the job configs.

`decoder_eval.cascade.DEFAULT_PATIENCE` is the cascade's default; a run reads
its job config's `patience` (`deploy/jobs.py`). Each says the same number.
"""

from __future__ import annotations

import pytest
from deploy_conf import composed

from decoder_eval.cascade import DEFAULT_PATIENCE


@pytest.mark.parametrize("job", ["eval", "latency"])
def test_a_job_s_patience_is_the_cascade_s_default(job: str) -> None:
    assert composed([f"job={job}"]).job.patience == DEFAULT_PATIENCE
