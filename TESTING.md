# Testing

This project has a fast default pytest suite intended to support the TFG
section on software validation. The suite focuses on deterministic checks that
run on CPU and do not download Hugging Face models.

## Categories

- Unit tests cover metrics, text preprocessing, tokenizer-independent dataset
  chunking, augmentation invariants, registry resolution, and tensor shape
  helpers.
- Integration tests use tiny fake models/tokenizers to exercise the PG-19
  causal-LM and needle-evaluation pipelines without loading real checkpoints.
- Reproducibility tests verify that shared seeding controls Python, NumPy, and
  Torch randomness.
- Resource tests validate memory-reporting behavior in the fast suite and
  provide opt-in slow CUDA/model-loading smoke tests for the GPU server.
- Regression tests cover long-context evaluation metadata fields, OOM-related
  memory metrics, and thinking/non-thinking GSM8K helper logic.

## Commands

Run the default suite:

```bash
.venv/bin/python -m pytest -q
```

Run only the optional slow checks on a suitable machine:

```bash
RUN_SLOW_TESTS=1 .venv/bin/python -m pytest -q -m slow
```

The default suite is expected to pass on CPU, avoid network/model downloads,
and skip the slow tests unless explicitly enabled.
