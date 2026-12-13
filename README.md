# jev-repro

A reproduction of TypeSafe's **Jev** ("System One") decision model: a server that speaks
Jev's API and a model distilled from publicly archived Jev answers.

Jev itself is closed: its weights, architecture details and tokenizer are not published.
So this project reproduces what can be observed, and measures how close it gets.

| Part | Status |
| - | - |
| API contract (`POST /v1/systemone`, `GET /v1/models`, request rules, error bodies) | Reproduced from TypeSafe's OpenAPI document, docs and the live API's own error responses |
| Answer readout (rounding, `score`, the confidence formulas) | Reproduced; consistent with every recorded Jev answer checked |
| Model behaviour (the probabilities) | Approximated by distillation: 0.92 agreement with held-out real Jev answers (below) |
| `usage` token counts | Estimated (Jev's tokenizer is not public): input within ~3%, output within ~1-3 tokens |
| Images and `box` questions | Not supported; the server refuses them |
| Run-to-run variation | Jev's answers vary slightly between identical requests; this model is deterministic |

## How close is it?

Agreement with real `jev-1.13.0` answers on held-out cases the model never saw, using
TypeSafe's EvalSafe metrics (1.0 = identical distributions). For scale: Jev agrees with
*itself* at 0.995-0.9995 across repeated runs of the same request, and the same metric applied to other models'
answers on the same cases gives the "yardstick" column.

| Held-out set | This model | Best other model vs Jev |
| - | - | - |
| EvalSafe, all five datasets (3,124 answers) | **0.919** | 0.940 (GPT-6 Astra + Claude Fable 5.1 consensus), 0.937 (Claude Opus 5) |
| - customer service | 0.950 | 0.957 |
| - invoice processing | 0.960 | 0.959 |
| - security incidents | 0.948 | 0.912 |
| - agent trace observability | 0.959 | 0.923 |
| - O*NET documents (a new question for every document) | 0.870 | 0.933 |
| Distillation corpus, held-out (3,500 answers) | 0.975 | - |
| Chinese chat triage archive (320 answers) | 0.875 | - |
| TypeSafe docs examples, `jev-1.14.0` (25 answers) | 0.891 | - |
| Open-Jev latency archive (20 answers) | 0.809 | - |

On EvalSafe overall this sits between GPT-5.6 Terra (0.919) and GPT-5.6 Sol (0.924) in how
closely it tracks Jev; nine models' numbers are in `results/yardstick_test.json`, ours in
`results/eval_d3_test.json`.

Where it falls short: questions of a kind it has not seen, on long documents (O*NET), and
languages other than English. There it gets the direction right more often than not but
hedges where Jev is decisive. The backbone is 0.8B parameters because that is what fits
this machine's shared GPU; the same code with a larger starting point (Kev-4B/9B/27B) is
the obvious next step.

## Run

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[gpu,dev]"
.venv/bin/python -m jev.server --port 8000          # serves checkpoints/jev-repro-0.8b

curl -s localhost:8000/v1/systemone -H "Authorization: Bearer any-key" -H "Content-Type: application/json" -d '{
  "model": "jev-latest",
  "state": "I was charged twice this month. Get me a human.",
  "questions": {"is_human_escalation": {"type": "noul", "instructions": "Is the customer asking for a human?"}}
}'
```

Set `JEV_API_KEYS=key1,key2` to accept only those keys. Clients written for TypeSafe's API
work against the server by pointing their base URL at it. `--device cpu` works without a
GPU (slower); `--gpu-fraction` caps the server's share of GPU memory.

## Layout

```
jev/contract.py   request schema, request rules, error bodies
jev/readout.py    probabilities -> wire answers (rounding, score, confidence)
jev/model.py      the decision model: state read once, one branch per question, pointer readout
jev/train.py      distillation onto recorded Jev answers
jev/usage.py      usage estimate
jev/engine.py     the model behind the server (GPU or CPU)
jev/server.py     the HTTP server
jev/metrics.py    TypeSafe's EvalSafe agreement metrics
jev/vendor/kev    backbone wrapper and pointer head from jaredpalmer/kev (Apache-2.0)
tools/            dataset building, evaluation, yardstick
tests/            contract and readout tests
```

## Data and credits

Training and test targets are real Jev answers published by others:

- TypeSafe's EvalSafe datasets (`typesafeAI/evalsafe-*`, Apache-2.0)
- `SargeDev/jev-distill-corpus-v3` (Apache-2.0): labels distilled from Jev 1.13
- Test only: response archives in the laya and Open-Jev repositories, and the examples in TypeSafe's docs

The model starts from `Qwen/Qwen3.5-0.8B-Base` with the `jaredpalmer/kev-0.8b` adapter.

## Reproduce the numbers

```bash
.venv/bin/python tools/build_dataset.py            # data/jev_records/{train,val,test}.jsonl
.venv/bin/python tools/yardstick.py                # how closely other models agree with Jev
.venv/bin/python -I tools/extra_archives.py <laya repo> <Open-Jev repo>   # extra test archives
# distil in three stages (about 5 hours on a 6 GB GPU share); stage one originally ran with an
# earlier batching rule, so a rerun will not match to the last digit
.venv/bin/python -m jev.train --out runs/d1 --steps 1500 --p-long 0.6 --long-room 700 --budget 3500 --scale-lr 1e-2
.venv/bin/python -m jev.train --out runs/d2 --init runs/d1/best --steps 5000 --p-long 0.85 --budget 4500 --scale-lr 3e-3
.venv/bin/python -m jev.train --out runs/d3 --init runs/d2/best --steps 4500 --p-long 0.85 --budget 4500 --lr 6e-5 \
    --head-lr 1e-4 --scale-lr 2e-3 --warmup 50 --seed 11 --source-weight evalsafe-onet=2.5
.venv/bin/python tools/evaluate.py --checkpoint runs/d3/best --limit-per-source 3500 --out results/eval_d3_test.json
.venv/bin/python -m pytest -q
```
