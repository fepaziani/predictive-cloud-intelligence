# Predictive Cloud Intelligence

**Can forecasts reduce capacity without increasing overloads?** On three held-out days of Microsoft Azure Functions data, a predictive policy used 3.89% fewer unit-hours than a fixed allocation. Against a reactive policy the gain was 2.59%, with just one fewer overload. The second comparison is the more demanding business case.

![Portuguese capacity dashboard showing the 72-hour replay](docs/dashboard.png)

## 1. Forecasting

The [source manifest](data/manifest.json) identifies 14 consecutive days, 618,545 function-day observations and 12,495,810,846 completed invocations. The pipeline drops identifiers and aggregates minute counts into five-minute bins across seven trigger categories and a separately modeled total. **Counts are recorded on completion.** Queued demand, execution duration and latency cannot be recovered from these counts.

Days 1–8 train three time-series baselines, XGBoost and a residual PyTorch MLP. Day 9 selects the lowest WAPE per stream and horizon. Days 10–11 calibrate reserve margins and anomaly thresholds. Days 12–14 evaluate rolling forecasts using only observations available at each forecast origin. The test has 864 targets per series. Each forecast estimates the individual five-minute bin ending at the requested horizon. WAPE divides the sum of absolute errors by the sum of actual counts.

| Lead | Selected model | Test WAPE | Last value |
|---|---|---:|---:|
| 5 min | Residual MLP | 2.23% | 3.52% |
| 15 min | XGBoost | 2.83% | 4.72% |
| 60 min | XGBoost | 3.11% | 3.45% |

See [all model results](bundle/card.json), including weaker streams. Aggregate accuracy can hide large local errors. Trigger-specific predictions need not sum to the pooled forecast.

## 2. Capacity simulation

The fixed policy uses the calibration volume quantile. Reactive and predictive policies add a nonnegative quantile of signed calibration errors to the last observation or the five-minute forecast. Each policy rounds up to whole units. One unit handles 76,957 completions per window for the pooled series, based on roughly 1/40 of median training volume. The simulator assumes immediate scaling and no backlog carryover.

| P95 policy | Unit-hours | Overload windows | Unserved share | Scenario cost at USD 0.08/unit-hour |
|---|---:|---:|---:|---:|
| Fixed | 3,312.00 | 74 | 0.278% | 264.96 |
| Reactive | 3,267.67 | 23 | 0.077% | 261.41 |
| Predictive | 3,183.17 | 22 | 0.062% | 254.65 |

The point forecast anticipated 32 of 74 fixed-policy overloads. With reserve it covered 61 of those windows and missed capacity in nine other windows. The replay models a hypothetical resource pool. There is no live scaling, measured billing, SLA claim or extrapolation to annual savings. Three days provide limited evidence about rare events.

## 3. Serving and monitoring

FastAPI serves the frozen JSON bundle. Startup verifies file hashes against the local manifest and checks the aggregate hash. These checks detect mismatch but do not authenticate external artifacts. Prometheus exposes the inference latency histogram, replay WAPE, alert counts and recent error ratio at /metrics. The latter metrics describe the historical test set. The dashboard tracks rolling MAE relative to calibration and flags residuals above the calibration P99. Five alerts on the total series have no incident labels. The Portuguese operations assistant explains savings, risk and deviations with deterministic calculations.

To run a real forecast against a local service, execute the following from the project root with Python dependencies installed.

```python
from cloud.features import load
import json, urllib.request
history = load()["all"][:288 * 11].tolist()
body = json.dumps({"stream":"all","history":history,"first_slot":0,"reserve":95}).encode()
req = urllib.request.Request("http://127.0.0.1:8012/api/forecast", body, {"Content-Type":"application/json"})
print(json.load(urllib.request.urlopen(req, timeout=15)))
```

Provide 289–4,032 complete consecutive bins, oldest first. Set first_slot to the first five-minute slot within the day, indexed from zero. Use the same units and aggregation as training. Check /docs for the schema and /api/replay for the frozen evaluation.

## 4. Run the product

```sh
docker compose up -d --build
```

Open [the local dashboard](http://127.0.0.1:8012). Compare P90, P95 and P99, change the unit price and select **Ir ao maior erro** to inspect the worst residual. Stop with `docker compose down`. No Azure credentials are needed. The service is intended for localhost.

For Python 3.12 on Linux x86-64 with libgomp, run the commands below in an isolated environment. The last command exports a self-contained offline HTML replay without API inference.

```sh
python -m pip install -r runtime.lock -r requirements-test.txt
python -m pytest -q
python -m cloud.api
```

Optional full reproduction in a separate environment, from the project root:

```sh
python -m pip install -r requirements-train.txt
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m cloud.ingest
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m cloud.train
```

Ingestion downloads the pinned public archive into work/ and rebuilds the included CSV. Training registers azure-demand in a local MLflow SQLite registry under work/registry.db, logging artifacts and test metrics. Inspect work/model before replacing bundle/ and rerun the tests. Numerical results may vary slightly between platforms. The test suite verifies all 24 deployed forecasts against the replay with one invocation of rounding tolerance, checks input boundaries and recomputes policy counts and capacity.

### Data attribution

[Microsoft Azure Functions 2019](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md) under [CC BY 4.0](data/LICENSE.txt). Modifications include aggregation by trigger, removal of identifiers, temporal binning, derived forecasts and policy simulations. No endorsement implied.

Mohammad Shahrad, Rodrigo Fonseca, Inigo Goiri, Gohar Chaudhry, Paul Batum, Jason Cooke, Eduardo Laureano, Colby Tresness, Mark Russinovich, Ricardo Bianchini. “Serverless in the Wild: Characterizing and Optimizing the Serverless Workload at a Large Cloud Provider”, in Proceedings of the 2020 USENIX Annual Technical Conference (USENIX ATC 20). USENIX Association, Boston, MA, July 2020.
