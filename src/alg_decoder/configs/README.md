# `src/alg_decoder/configs`

The shipped decoder configurations, one JSON file per decoder. Each file states
every knob of every stage, with no defaults, in the canonical form
`config.dumps` writes. The schema is the dataclasses of `../config.py`
(`Config`: a `decoder` block, the decoder's identity, and an `execution` block
that never changes a decode); each stage's knobs are its kind's dataclass in
`../stages/`.

## Files

| File | Contents |
|---|---|
| `loss_relay_vote_8ms_2026_11.json` | The paper's loss-aware BP ensemble: nine passes of loss-aware Relay-BP with correlation patches, read at points up to the 8 ms budget by the parallel-pass vote (`gpu_relay_largest`), then by the first pass that accepts. `config.TUNED`. |
| `loss_relay_vote_4ms_2026_11.json` | The same ensemble stopped at the 4 ms read point. |
| `loss_relay_vote_2ms_2026_11.json` | The same ensemble stopped at the 2 ms read point. |
| `loss_relay_vote_1ms_2026_11.json` | The same ensemble stopped at the 1 ms read point. |
| `loss_budget_stack_24_layers_2026_11.json` | A GPU window cascade under per-stage latency budgets, every whole-window stage on the 24 colored sub-layers: split-type BP and relay front stages, then nine relay passes read by `gpu_relay_agree`. |
| `loss_budget_stack_2026_11.json` | A GPU window cascade under per-stage latency budgets doubling up to 4 ms: split-type BP, BP and relay stages. |
| `loss_reliable_first_2026_11.json` | A full-shot loss cascade: GPU BP and relay stages ordered most reliable first, then the five CPU strategies (`cpu_sweep` ... `cpu_relay_table`). |
| `loss_fallback_cpu_ip_2026_11.json` | The boundary fallback of the lossy window cascades in `deploy/`: a CPU BP sweep, then the Gurobi integer program (`ip`), which needs a Gurobi license. |

## Usage

```python
from alg_decoder import config

cfg = config.named("loss_relay_vote_8ms_2026_11")  # or config.named("tuned")
```

To make a new config, load a shipped one, change it with `dataclasses.replace`,
and write it with `config.dumps`; the loader refuses a missing or unknown knob
and any value its kind's check rejects.
