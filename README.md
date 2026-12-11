<h1 align="center">ExperimentFlow</h1>

A goal-based machine learning pipeline that takes you from a raw tabular dataset and a goal to a validated baseline, automated hyperparameter tuning, and locally tracked models — without executing fragile LLM-generated code or melting your laptop.

## The Problem

Going from a raw dataset to a tuned, comparable set of tabular ML models usually breaks down in five places:

1. **Messy real-world data breaks pipelines silently or at fit time** — numeric columns stored as strings because of blank spaces (`" "`), unhandled nulls, identifier columns leaking into features, or invalid scikit-learn arguments.
2. **LLM-generated training scripts are brittle** — asking an LLM to write raw Python often fails on schema mismatches, deprecated kwargs, or leakage.
3. **Local machines choke on real datasets** — multi-million-row files and slow estimators (Random Forests, Gradient Boosting, SVMs) stall a laptop.
4. **Hyperparameter tuning is tedious and forgetful** — manually tweaking parameters across terminal runs loses track of what was already tried and why.
5. **No visibility into results or LLM spend** — terminal output scrolls away and you rarely know what a single experiment actually cost in tokens.

## How it works

1. **Ingest & Profile (`data_ingestion.py`, `dataset_profile.py`):** Loads CSV, Parquet, Excel, or remote Parquet URLs (`source_type: "api"`) into Polars and computes full-frame column statistics and hints.
2. **Plan (`data_analysis.py`):**
   - **Step 1:** Reads `user_initial_query` from `data.yaml` (or uses a default analysis prompt) and returns a structured `InitialAnalysis` (overview, task type, candidate targets, reasoning).
   - **Step 2:** Takes your interactive CLI refinement and produces a concrete `Analysis` plan (preprocessing steps + candidate models for Regression, Classification, or Clustering).
3. **Validate & Transform (`validator.py`, `data_pipeline.py`):** Repairs the plan against the live DataFrame (coercing dirty numeric strings, preventing target leakage, fixing imputer/encoder params, auto-imputing nulls, auto-encoding raw strings) and builds a `ColumnTransformer` with Polars output.
4. **Parallel Baseline on Modal (`training.py`, `modal_training.py`):** Trains all baseline candidates in parallel on Modal, streams each result live to the terminal, logs every run to local SQLite MLflow, and selects the **top 2 performers**.
5. **Goal-Based Hyperparameter Tuning (`agent_workflow.py`, `search_policy.py`, `agent_memory.py`):**
   - Runs a checkpointed LangGraph loop (`recall → plan → gate → execute → decide`).
   - A LangChain agent (`create_agent`) inspects `column_profile` and `past_runs` from MLflow and proposes new hyperparameter trials restricted to the top 2 models.
   - Stops as soon as a tuning batch beats the baseline by `min_delta` or reaches `max_iterations` / `max_models`.
6. **Final Summary (`token_usage.py`):** Prints the ranked top performers across baseline + tuned runs alongside total LLM calls, input/output/thinking tokens, and estimated cost for that experiment thread.

## Why MLflow is used?

One prompt can train several models, and the terminal only keeps the last score on screen. I use MLflow so each model is its own run: the hyperparameters, the validated plan, the metrics, and the fitted estimator. Those runs stay in `./mlruns` and can be compared in the UI after the process exits. All the trained models will be in this directory.

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000).

### 1. Installation

```bash
git clone https://github.com/AmishKakka/ExperimentFlow.git
cd ExperimentFlow

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Credentials

Create a `.env` file in the project root:
```env
GEMINI_API_KEY="your_api_key_here"
```

Connect Modal once:
```bash
modal setup
```

### 3. Configure & Run

Point `data.yaml` at your dataset (`csv`, `parquet`, `excel`, or `api` Parquet URL), set `user_initial_query`, and tune budgets under `data.agent` (`max_iterations`, `max_models`, `batch_size`, `min_delta`, `require_approval`, `parallel_workers`, `max_fit_rows`, `silhouette_sample`).

Then run:
```bash
python3 main.py
```

When `require_approval` is `true`, `main.py` prompts interactively (`y/n/q`) before each tuning batch. If you pause a run (`q`) or run non-interactively, manage the saved checkpoint with:

```bash
python3 main.py --approve   # Approve and resume the paused tuning batch
python3 main.py --reject    # Reject the paused batch and stop
python3 main.py --status    # Inspect the saved thread state and summary
python3 main.py --fresh     # Start a brand-new experiment thread
```

## Pointers
1. You can only use a single dataset at a time.
2. Will add nice UI to better manage the flow.
