# Harness requirement tests

This folder contains 9 test files (14 tests total): one standalone file for each of the 8 harness requirements, plus `test_provider_and_harbor_adapters.py` for provider payload formatting and the Harbor sandbox adapter.

| Requirement | Test file |
| --- | --- |
| Agent loop | `test_agent_loop.py` |
| Tools | `test_tools.py` |
| Sandbox | `test_sandbox.py` |
| Context management | `test_context_management.py` |
| Verification | `test_verification.py` |
| Budgets and stopping | `test_budgets_and_stopping.py` |
| Permissions | `test_permissions.py` |
| Trace and resume | `test_trace_and_resume.py` |

## Prerequisites

- Install the backend Python dependencies as described in the [root README](../../../README.md).
- Start the Docker daemon before running tests (the requirement tests spin up real sandbox containers).

## Running tests

Run these commands from the repository root:

```bash
# Run all 14 harness-requirement and adapter tests (expected: 14 passed)
pytest -q backend/tests/harness_requirements

# Run any single requirement file independently
pytest -q backend/tests/harness_requirements/test_verification.py

# Run the full offline repository suite (expected: 107 passed, 7 skipped)
python3 -m pytest
```

The 7 skips in the full suite are expected offline: 6 live Bedrock tests (enabled by setting `BEDROCK_TEST_MODEL` with AWS Bedrock credentials) and 1 Harbor integration test (requires the Harbor CLI). See the root README for live Bedrock and Harbor setup.
