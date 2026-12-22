import numpy as np
import pandas as pd
import pytest
from rocky_advanced.core.metrics import coefficient_of_variation, particle_size_distribution, coordination_number

def test_cv_constant_data_is_zero():
    assert coefficient_of_variation([4,4,4]) == 0

def test_cv_ignores_nonfinite():
    assert coefficient_of_variation([1,2,np.nan]) == pytest.approx(47.140452)

def test_psd_fractions_sum_to_100():
    result=particle_size_distribution([1,2,3,4],bins=2)
    assert result.fraction_pct.sum() == pytest.approx(100)

def test_coordination_counts_both_contact_ends():
    df=pd.DataFrame({"a":[1,1,2],"b":[2,3,3]})
    result=coordination_number(df,"a","b")
    assert result["contact_pairs"] == 3
    assert result["participating_particles"] == 3
    assert result["mean_coordination"] == 2
