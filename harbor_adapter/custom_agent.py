from __future__ import annotations
import sys
from pathlib import Path
from typing import Any

# Ensure `backend/app` is importable when invoked from Harbor's CLI
_BACKEND_DIR = str((Path(__file__).resolve().parents[1] / "backend"))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from app.core.agent_loop import AgentLoop
from app.models.provider_adapter import create_provider
from app.persistence.db import TraceStore
from app.sandbox.harbor_backend import HarborSandboxBackend
from app.tools.registry import HarborRunCommandArgs, ToolRegistry
from app.verification.verifier import Verifier


class OneClarityHarborAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "oneclarity-harness"

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        max_steps: int = 80,
        max_cost_usd: float = 1.00,
        max_seconds: int = 840,
        max_self_check_nudges: int = 1,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.max_steps = int(max_steps)
        self.max_cost_usd = float(max_cost_usd)
        self.max_seconds = int(max_seconds)
        self.max_self_check_nudges = int(max_self_check_nudges)

    def version(self) -> str | None:
        return "0.2.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        return None

    def _parse_provider_and_model(self) -> tuple[str, str]:
        raw = self.model_name or "mock/mock-v1"
        if "/" in raw:
            provider, model = raw.split("/", 1)
            return provider, model
        if raw.startswith("claude"):
            return "anthropic", raw
        if raw.startswith(("gpt", "o1", "o3", "o4")):
            return "openai", raw
        return "mock", raw

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        provider_name, model = self._parse_provider_and_model()
        provider = create_provider(provider_name)

        sandbox = HarborSandboxBackend(environment)
        await sandbox.start()

        trace_db = Path(self.logs_dir) / "trace.db"
        store = TraceStore(db_path=trace_db)
        tools = ToolRegistry(
            sandbox,
            repo_label=sandbox._workdir,
            run_command_args_model=HarborRunCommandArgs,
        )

        loop = AgentLoop(
            provider=provider,
            tools=tools,
            store=store,
            model=model,
            provider_name=provider_name,
            max_steps=self.max_steps,
            max_cost_usd=self.max_cost_usd,
            max_seconds=self.max_seconds,
            max_identical_actions=3,
            permission_mode="autonomous",
            verifier=Verifier(test_command=None, auto_detect=False),
            max_self_check_nudges=self.max_self_check_nudges,
        )

        summary = await loop.run(task=instruction)

        # Populate Harbor's native AgentContext for benchmark aggregation.
        # Harbor defines n_input_tokens as including cached input tokens.
        context.n_input_tokens = summary.input_tokens + summary.cached_tokens
        context.n_cache_tokens = summary.cached_tokens
        context.n_output_tokens = summary.output_tokens
        context.cost_usd = summary.total_cost_usd
        meta = dict(context.metadata or {})
        meta.update(
            {
                "run_id": summary.run_id,
                "status": summary.status,
                "steps": summary.steps,
                "stop_reason": summary.stop_reason,
                "compactions": summary.compactions,
                "harness_version": self.version(),
                "trace_db": str(trace_db),
            }
        )
        context.metadata = meta
