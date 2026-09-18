## Summary

<!-- What changed and why. -->

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] **Metric or evaluation-protocol change** (see the integrity checklist below)
- [ ] Documentation
- [ ] Infrastructure / CI / packaging

## Research-integrity checklist

**Every box must be honestly checked or explicitly explained.**

- [ ] No fabricated, placeholder or estimated numbers are committed
- [ ] No metric returns a plausible default when its input is absent — missing stays `None`
- [ ] The baseline and RAG arms are still scored by identical code against identical evidence
- [ ] Metric names still state what is actually computed
- [ ] `results/` contains no committed run artifacts
- [ ] New configuration is recorded in the run manifest

## Engineering checklist

- [ ] `make check` passes (lint + tests)
- [ ] Tests require no API key and no network access
- [ ] New or changed behaviour is covered by tests
- [ ] Documentation updated (`docs/METRICS.md`, `docs/EVALUATION_PROTOCOL.md`, … as relevant)

## If this changes what a number means

<!-- Describe the change, why it is correct, and which previously reported numbers become
incomparable. This is a MAJOR version change — see docs/RELEASE.md. -->

## Validation

<!-- Commands you ran and their results. -->
