import pytest

from model_observability.model import ChurnModel, train_model


@pytest.fixture(scope="session")
def model() -> ChurnModel:
    return train_model()
