import numpy as np
import pandas as pd
import pytest

from model_observability.data import FEATURES, TARGET, generate_customers


def test_same_seed_gives_same_customers():
    first = generate_customers(200, np.random.default_rng(7))
    second = generate_customers(200, np.random.default_rng(7))
    pd.testing.assert_frame_equal(first, second)


def test_different_seeds_give_different_customers():
    first = generate_customers(200, np.random.default_rng(7))
    second = generate_customers(200, np.random.default_rng(8))
    assert not first.equals(second)


def test_customers_are_complete_and_within_the_serving_contract():
    customers = generate_customers(2000, np.random.default_rng(7))
    assert list(customers.columns) == [*FEATURES, TARGET]
    assert not customers.isna().any().any()
    assert customers["tenure_months"].between(0, 600).all()
    assert customers["monthly_charges"].between(18, 130).all()
    assert customers["support_tickets_90d"].between(0, 100).all()
    assert set(customers[TARGET]) == {0, 1}


def test_rejects_non_positive_row_count():
    with pytest.raises(ValueError, match="positive"):
        generate_customers(0, np.random.default_rng(7))
