# Systems world model

Can a frozen DreamerV3 model help Qwen rank the service that caused an incident first? The [empirical study](reports/dreamer-study/README.md) compares BARO, AMD-hosted Qwen, Qwen with a Dreamer ranking, and Dreamer alone. It links to all 28 published experiments across 14 collections.

[Reproduce the paper](submission/README.md) to verify the published scores offline or repeat the four-method RCAEval experiment.

## Code, data, and models

| Part | Where to start | What it does |
|---|---|---|
| Experiment code | [benchmark/paired_study.py](benchmark/paired_study.py) | Runs the paper’s four-way comparison. It reads an incident, gets rankings from BARO, Qwen, Qwen with Dreamer, and Dreamer alone, then checks each ranking against the answer key. |
| RE2 training code | [World-model trainer](benchmark/dreamer.py), [training-only diagnosis head](benchmark/supervision.py), [classifier](benchmark/confirmation.py) | Trains one model per application and seed, then fits the service classifier on frozen Dreamer states. |
| Dreamer scoring code | [benchmark/frozen_re3_readout.py](benchmark/frozen_re3_readout.py) | Loads one trained Dreamer model and its classifier. Dreamer summarizes the readings over time. The classifier uses that summary to rank the services. |
| Checkout training code | [microservice](microservice) | Collects checkout incidents, trains a model, and tests it on another batch. This is the workflow behind **Queue experiment**. |
| Web UI and jobs | [launcher](launcher) | Accepts dataset uploads, launches training jobs, and stores and displays results. |
| Data | Submission folder `data/` | Each collection has a `blind/` folder with incident readings and a manifest of training and test IDs. `answers.json` separately names the faulty service. The runner uses the lab copy by default. |
| Trained models | Submission folder `frozen-models/` | Each application has two Dreamer checkpoints, one for seed 42 and one for seed 43. The matching `readout-42/` and `readout-43/` folders hold the classifiers. The live runner uses the lab copies. Qwen is a separate model served by the lab. |

In the submission ZIP, `code/`, `data/`, `frozen-models/`, and `results/` sit side by side. A repeat of the paper uses those saved models. The checkout UI trains a new one.

## What runs today

Use **Queue experiment** in the UI to train on checkout incidents, fit the diagnosis classifier, and evaluate on a fresh batch. Use the command below to repeat a published RCAEval comparison with frozen models. Earlier forecast, retry, and queue experiments remain available through their existing history entries and report downloads.

## Train the RE2 checkpoints

From the repository root, point `SUBMISSION` at the extracted Team-Dreamers folder. Use a separate Python 3.11 environment for training because the training and repeat dependencies pin different NumPy versions. The submission supplies the prepared incidents and the pinned upstream DreamerV3 source.

```sh
export SUBMISSION=/absolute/path/to/Team-Dreamers
export DREAMER_SOURCE="$SUBMISSION/third-party/dreamerv3"
python3.11 -m venv .venv/train
.venv/train/bin/python -m pip install -r requirements-cpu.txt
```

Run the following in Bash from the repository root. It trains six checkpoints, one for each application and seed. Each model sees 60 RE2 training incidents. The classifier uses only their service labels. The third repetition of each fault (30 incidents per application) is held out. RE1 and RE3 are used only for evaluation.

```bash
(
  set -e
  for dataset in rcaeval-confirm-v1 rcaeval-re2-ss rcaeval-train-ticket; do
    # Online Boutique, Sock Shop, and Train Ticket, respectively.
    incidents="$SUBMISSION/data/$dataset"
    for seed in 42 43; do
      model="artifacts/training/$dataset/model-$seed"
      readout="artifacts/training/$dataset/readout-$seed"
      .venv/train/bin/python -m benchmark.dreamer \
        --data "$incidents/blind" --train-answers "$incidents/train-answers.json" \
        --seed "$seed" --steps 32000 --diagnosis-supervision --out "$model"
      .venv/train/bin/python -m benchmark.confirmation \
        --root "$model" --data "$incidents/blind" \
        --answers "$incidents/train-answers.json" --out "$readout"
    done
  done
)
```

Use fresh output directories for each training attempt. The trainer saves the Dreamer checkpoint under `model-<seed>/checkpoint`. The classifier writes `post_mean_full-probe.npz` for Dreamer states and `raw-probe.npz` for the telemetry baseline. These outputs stay local. The repeat runner below uses the published, checksum-pinned lab models and can run independently of training.

## Repeat an experiment

The runner starts from the prepared incident windows, runs BARO, executes both frozen Dreamer seeds, queries Qwen, seals the rankings, and scores them against the service labels. The enhanced condition replaces metric-presence flags with their RE2 training averages. Both conditions use the same measurements and checkpoints.

Use Python 3.12 or 3.13, Git, and SSH. Install the client dependencies into a virtual environment.

```sh
python3 -m venv .venv/repeat
. .venv/repeat/bin/activate
python -m pip install -r benchmark/requirements.txt
python benchmark/paired_study.py --dataset trace-pair-ss --condition both
```

To repeat both conditions on the nine RCAEval datasets in the paper, run:

```sh
python benchmark/paired_study.py --condition both \
  --dataset re1-ob re1-ss re1-tt re2-ob re2-ss re2-tt re3-ob re3-ss re3-tt
```

| To repeat | Command arguments |
|---|---|
| RE1 Train Ticket, enhanced only | `--dataset re1-tt --condition enhanced` |
| Two external collections, original indicators | `--dataset opennet-ss tvdiag-ss --condition original` |
| Full study, with new Experiments UI entries | `--dataset all --condition both --publish` |

RCAEval dataset IDs follow `re{1,2,3}-{ob,ss,tt}` for Online Boutique, Sock Shop and Train Ticket. The external IDs are `porto-ss`, `opennet-ss`, `legacy-ss` and `tvdiag-ss`. The eight-case, two-service lab is `trace-pair-ss`. Use `--help` for the full list.

**Lab access.** The runner uses the existing AMD Qwen endpoint and the `systems-world-model-lab` namespace. It requires authorized SSH access to the AMD host and its lab kubeconfig. Set `SWM_AMD_SSH=user@amd-halo` to use your SSH identity. When running on the AMD host itself, set `SWM_STUDY_ON_AMD=1`. Run one frozen inference job at a time with the launcher idle. The runner briefly scales down the lab inference deployment and restores it when the job exits.

**Inputs.** By default the runner retrieves checksum-pinned incident bundles from the lab volume and clones the pinned upstream RCAEval revision for BARO. The same lab volume supplies the frozen checkpoints, diagnosis readouts, and Dreamer runtime. Use `--data-root DIR` for an existing prepared dataset tree or `--upstream DIR` for an existing checkout. The [input bundle checksums](benchmark/pins/inputs.json), [checkpoint checksums](benchmark/pins), and [inference job definition](benchmark/frozen-job.json) are included in this checkout.

**Outputs.** Each invocation creates a fresh directory under `artifacts/repeats/` or the path supplied with `--output`. Each cohort has sealed per-incident rankings and a scored JSON report per condition in `reports/<dataset>/`. Reports include top-1, top-3, gains, losses, and coverage. Publishing adds the verified UI link to the local report. Running without `--publish` leaves the published study intact.

## Training and operation

- [Training and validation](docs/TRAINING.md) describes the separate service-trajectory training workflow.
- [Experiments UI](docs/EXPERIMENTS_UI.md) describes shared lab access and operation.
- [Upstream provenance](UPSTREAM.md) identifies the Dreamer implementation.
