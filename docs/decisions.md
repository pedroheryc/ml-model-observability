# Design decisions

Short records of choices worth defending in a review or interview.

## D1: Train a small churn model here instead of depending on ml-churn-serving

The replay needs a churn model with a known feature contract. Installing ml-churn-serving
would bring MLflow and FastAPI along, and calling its API would require a running server in
every test. This repo copies the synthetic data generator and trains the same kind of
baseline in under a second. Trade-off: the generator exists in two repos and has to be kept
in step by hand. Monitoring the real API is planned for the integration phase of the roadmap.

## D2: Simulated latency

Measured latency differs on every run, so neither the logs nor a latency alert test would be
reproducible. Latency is drawn from a seeded lognormal distribution, which has the long right
tail typical of response times. The numbers say nothing about how fast the model is.

## D3: One random stream per quantity

Customers, arrival times, latency, label delays and missing values each use a separate
stream derived from the seed. With one shared stream, adding a fault would shift every later
draw, and two scenarios with the same seed would have nothing in common. With separate
streams, the normal replay is an exact control for the degraded one.

## D4: Faults corrupt the input, not the customer

The degraded scenario models an upstream data problem: the model receives wrong charges and
missing ticket counts while the customers behave as before. Outcomes are therefore the same
in both scenarios. This is data drift without concept drift; a change in how customers
behave would need its own scenario.

Missing ticket counts are imputed with the training median. ml-churn-serving rejects such
requests with a 422 instead. Imputing keeps the failure silent, which is the case that needs
monitoring.

## D5: Labels in a separate file, ordered by arrival

Outcomes become known days after the prediction. Putting them on the request line would make
it easy to compute a metric with labels that were not available yet. `labels_as_of` makes the
point in time explicit.
