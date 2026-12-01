# Team Dreamers · CS 580

The technical report is provided separately as technical-report.pdf.

## Verify the paper offline

From this directory, run `python3 verify_results.py`. With Python’s standard library, it checks the sealed rankings against their hashes and recomputes top-1, top-3, and paired outcomes for all 555 test incidents across nine datasets under both input conditions.

## Set up the repeat and training environments

From `code/`, run these commands once. The benchmark client and CPU Dreamer use different NumPy versions. In a new shell, set `DREAMER_SOURCE` again before running Dreamer.

    python3.12 -m venv .venv/client
    .venv/client/bin/python -m pip install -r benchmark/requirements.txt
    python3.12 -m venv .venv/train
    .venv/train/bin/python -m pip install -r requirements-cpu.txt
    export DREAMER_SOURCE="$PWD/artifacts/upstream/dreamerv3"
    mkdir -p "$(dirname "$DREAMER_SOURCE")"
    git clone https://github.com/danijar/dreamerv3.git "$DREAMER_SOURCE"
    git -C "$DREAMER_SOURCE" checkout --detach e01491fad6434b2245a3b8ca201dd7faedcc458c

## Repeat RE3 Sock Shop with local Dreamer and AMD Qwen

From `code/`, with the AMD model URL reachable, run all four methods on the same 30 held-out incidents:

    .venv/client/bin/python benchmark/paired_study.py --dataset re3-ss --condition both \
      --dreamer-python .venv/train/bin/python \
      --model-url http://amd-halo:8081/v1/chat/completions --model qwen36

The runner checks both seeds’ model hashes, downloads the pinned BARO source on first use, and prints the output directory. Compare `summary.scores` in its `reports/re3-ss/original.json` and `all.json` with the [published receipts](results/re3-ss). Use `--dataset all` for all nine datasets. [Published experiments](study-runs.md)

To use another compatible model, set `--model-url` and `--model`; set `SWM_MODEL_API_KEY` if it requires a bearer token. For the optional Kubernetes run, omit `--dreamer-python` and select a kubectl context authorized for `systems-world-model-lab`.

## Train an RE2 checkpoint and classifier

Using the environments above, train Sock Shop seed 42 from `code/`, then fit the service classifier on frozen Dreamer states:

    export PYTHONPATH="$PWD:$DREAMER_SOURCE"
    dataset=../data/rcaeval-re2-ss
    output="$PWD/artifacts/training/rcaeval-re2-ss"
    seed=42
    .venv/train/bin/python -m benchmark.dreamer --data "$dataset/blind" --train-answers "$dataset/train-answers.json" --steps 32000 --seed "$seed" --out "$output/model-$seed"
    .venv/train/bin/python -m benchmark.confirmation --root "$output/model-$seed" --data "$dataset/blind" --answers "$dataset/train-answers.json" --out "$output/readout-$seed"

For all six checkpoints, repeat with seeds 42 and 43 for `rcaeval-confirm-v1` (Online Boutique), `rcaeval-re2-ss` (Sock Shop), and `rcaeval-train-ticket` (Train Ticket). Set the dataset and output paths for each application.

To check the newly trained seed on RE3 Sock Shop, run:

    .venv/train/bin/python -m benchmark.rank_incidents --root "$output/model-$seed" --probe "$output/readout-$seed/post_mean_full-probe.npz" --data ../data/rcaeval-re3-ss/blind --out "$output/re3-original"

For the enhanced condition, add `--training-mask-probe "$output/readout-$seed/raw-probe.npz"` and choose a fresh output directory. Each run writes the service rankings to `ranks.json`.

## What is in the submission?

| Part | Where to look | What it contains |
|---|---|---|
| Code | [code/benchmark/paired_study.py](code/benchmark/paired_study.py) | The runner that compares the four methods. |
| RE2 training | [Dreamer trainer](code/benchmark/dreamer.py) and [service classifier](code/benchmark/confirmation.py) | Train one checkpoint per application and seed, then fit the classifier on frozen Dreamer states. |
| Data | [data](data) and [DATA.md](DATA.md) | Recorded service measurements, training and test splits, and answer keys. |
| Models | [frozen-models](frozen-models) and [MODEL-ARTIFACTS.md](MODEL-ARTIFACTS.md) | Two trained Dreamer models per application and their classifiers. Qwen runs separately on the lab server. |
| Results | [results](results) | Each method’s saved list of services for each incident, plus the scores used in the paper. |

## Walkthrough of the code

For a benchmark repeat, start with [paired_study.py](code/benchmark/paired_study.py). It uses the saved models. To see how those models were built, start with [dreamer.py](code/benchmark/dreamer.py) and then read [confirmation.py](code/benchmark/confirmation.py).

![RCAEval workflow from RE2 training through held-out service ranking and scoring](figures/rcaeval-workflow.png)

### Training on RE2

| File | What it does |
|---|---|
| [dreamer.py](code/benchmark/dreamer.py) | Feeds recorded incidents to DreamerV3 one telemetry window at a time. It trains on 60 RE2 incidents for one application and saves the model checkpoint. |
| [replay.py](code/benchmark/replay.py) | Turns an incident’s measurements into ordered windows. Training and inference share this format. During inference it passes the windows through the saved model to get a numerical summary of the incident, called the Dreamer state. |
| [supervision.py](code/benchmark/supervision.py) | Adds a training task that asks Dreamer to predict the faulty service from its state. The service label supplies the answer for this task and stays out of the telemetry input. |
| [confirmation.py](code/benchmark/confirmation.py) | Freezes the trained Dreamer model, collects its states for the training incidents, and fits a separate linear classifier. The classifier learns to turn a state into one score per service. This step also saves the training averages used in the enhanced condition. |

### Testing on held-out incidents

| File | What it does |
|---|---|
| [paired_study.py](code/benchmark/paired_study.py) | Coordinates BARO, Qwen, Qwen with Dreamer, and Dreamer alone. It saves each method’s rankings before scoring them against the answer key. |
| [run_frozen_job.py](code/benchmark/run_frozen_job.py) | Packages the blind incidents and inference code, starts the Kubernetes Job, and collects the rankings. Its fusion function combines the two seeds’ service rankings. |
| [rank_incidents.py](code/benchmark/rank_incidents.py) | Runs locally or inside the Job. For each incident, it obtains the frozen Dreamer state, applies the saved classifier, and writes the services in score order. The original and enhanced conditions use the same trained weights. |
| [blind_agent_eval.py](code/benchmark/blind_agent_eval.py) | Builds the telemetry evidence for an anonymous incident and sends requests to Qwen. The study runner controls whether Qwen also sees Dreamer’s ranking. |

### Supporting files

| File | What it does |
|---|---|
| [requirements-cpu.txt](code/requirements-cpu.txt) and [benchmark/requirements.txt](code/benchmark/requirements.txt) | Pin the Python dependencies for CPU training and for the benchmark repeat, respectively. |
| [frozen-job.json](code/benchmark/frozen-job.json) | Defines the Kubernetes Job template. The job runner fills in the command for each run. |
| [ob.sha256](code/benchmark/pins/ob.sha256), [ss.sha256](code/benchmark/pins/ss.sha256), [tt.sha256](code/benchmark/pins/tt.sha256) | Record the expected model and classifier file hashes for Online Boutique, Sock Shop, and Train Ticket so the runner can check which artifacts it used. |
| [__init__.py](code/benchmark/__init__.py) | Marks the benchmark directory as a Python package so the modules can import one another. |
