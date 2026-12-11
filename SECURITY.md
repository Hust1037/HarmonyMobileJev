# Security Policy

## Scope & Defensive Posture

HarmonyMobileJev operates on untrusted third-party mobile UI trees and screenshots. The project enforces defense-in-depth at the perception boundary:

- **L1 Deterministic UI Sanitizer (`harmony_mobile_jev.perception.ui_normalizer`)**: Scans both visible and hidden (`visible=false`) ArkUI nodes for Forged Policy declarations, agent control-flow hijack directives, and credential exfiltration lures before any text reaches System One (Jev) or System Two (LLM).
- **Least-Privilege Device Actions**: `ActionExecutor` validates every element index against the latest normalized screen snapshot before dispatching input to `hdc` / `hmdriver2`.
- **Credential Hygiene**: API keys are loaded from environment variables or `~/.hmjev/config.json` and masked via `mask_secret()` in all CLI status outputs. Never commit `.env.local` or live API keys.

## Reporting a Vulnerability

Please **do not** open public GitHub issues for security vulnerabilities or active prompt-injection bypasses.

Instead, report privately to the repository maintainers with:
1. Affected module and version (`hmjev --version` or commit hash).
2. Minimal reproduction payload (sanitized `dumpLayout` JSON or CLI command).
3. Impact assessment and suggested mitigation if available.

We aim to acknowledge reports within 48 hours and publish a fix or advisory promptly.
