## Summary
<!-- Concisely describe what changed and why -->

## Architecture Layer(s) Touched
- [ ] `core` (models, config, intent)
- [ ] `perception` (ui_normalizer, grid_overlay, ocr_extractor)
- [ ] `cognition` (jev_client, llm_client, router, criteria)
- [ ] `execution` (executor, drivers)
- [ ] `runtime` (agent, goal_runner, audit_runner)
- [ ] `reporting` / `cli`
- [ ] `docs` / `tests` / CI

## Verification
- [ ] `make test` passes locally
- [ ] `make lint` / `make typecheck` pass (if dev tools installed)
- [ ] Added/updated unit or integration tests covering the change
- [ ] No live API keys or `.env.local` files committed
