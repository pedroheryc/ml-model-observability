import numpy as np
from sklearn.metrics import roc_auc_score

from model_observability.data import TARGET, generate_customers
from model_observability.model import train_model


def test_model_ranks_unseen_customers(model):
    customers = generate_customers(5000, np.random.default_rng(1))
    assert roc_auc_score(customers[TARGET], model.score(customers)) > 0.8


def test_training_is_reproducible(model):
    customers = generate_customers(500, np.random.default_rng(1))
    np.testing.assert_array_equal(train_model().score(customers), model.score(customers))


def test_missing_value_scores_like_the_training_median(model):
    customers = generate_customers(100, np.random.default_rng(1))
    missing = customers.assign(support_tickets_90d=np.nan)
    median = customers.assign(support_tickets_90d=1)
    np.testing.assert_array_equal(model.score(missing), model.score(median))


def test_version_identifies_the_training_data():
    assert train_model(n_rows=300, seed=3).version == "baseline-n300-seed3"
