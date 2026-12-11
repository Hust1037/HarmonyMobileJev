# Contributing to HarmonyMobileJev

Thank you for contributing to HarmonyMobileJev! This repository follows clean layered engineering practices.

## Local Development Setup

```bash
pip install -e ".[dev]"
```

Optional high-speed HarmonyOS daemon driver:

```bash
pip install -e ".[hmdriver]"
```

## Engineering Commands

Use the `Makefile` targets before opening a pull request:

```bash
make test              # Run all unit + integration tests
make test-unit         # Fast unit tests only
make test-integration  # End-to-end mock agent & CLI integration tests
make lint              # Static linting via ruff
make typecheck         # Static type checking via mypy
make check             # Full quality gate (lint + typecheck + tests)
```

## Architectural Rules

1. **Respect Layer Boundaries**: Follow the unidirectional dependency DAG defined in [ARCHITECTURE.md](ARCHITECTURE.md). Never import `runtime` or `cli` from `core`, `perception`, `cognition`, `execution`, or `reporting`.
2. **Keep Tests Offline & Deterministic**: All unit and integration tests must run without a physical HarmonyOS device or live network access (use `MockHarmonyDriver`, `MockJevClient`, `MockLLMClient`).
3. **Lazy Optional Dependencies**: Keep `PIL` (`pillow`) and `hmdriver2` imports lazy where appropriate so lightweight CLI paths (`ping`, `devices`, `status`) remain fast and resilient.
4. **Never Hardcode App-Specific Hacks**: Prefer general ArkUI structural rules, `EscalationRouter` signals, and `WorkingMemory` over single-app workarounds.
5. **Security & Secrets**: Never commit `.env.local`, device traces containing sensitive data, or API keys.

## Commit & PR Checklist

- [ ] Changes are scoped to the right package layer
- [ ] New behavior is covered by tests in `tests/unit/` or `tests/integration/`
- [ ] `make test` passes with zero warnings
- [ ] `docs/ARCHITECTURE.md` / `README.md` updated if public APIs or CLI flags changed
