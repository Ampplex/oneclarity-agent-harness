# Harness requirement tests

| Requirement | Test entry point |
| --- | --- |
| Agent loop | `test_agent_loop.py` |
| Tools | `test_tools.py` |
| Sandbox | `test_sandbox.py` |
| Context management | `test_context_management.py` |
| Verification | `test_verification.py` |
| Budgets and stopping | `test_budgets_and_stopping.py` |
| Permissions | `test_permissions.py` |
| Trace and resume | `test_trace_and_resume.py` |

Each requirement-named file contains its test bodies directly, so every file can be run independently.

Run:

```bash
pytest -q backend/tests/harness_requirements
```

The supporting provider and Harbor adapter tests are retained in `test_provider_and_harbor_adapters.py`.
