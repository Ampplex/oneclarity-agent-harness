from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class CommandResult:
    exit_code: int
    output: str
    timed_out: bool = False


class SandboxBackend(ABC):
    @property
    @abstractmethod
    def container_id(self) -> str | None:
        raise NotImplementedError

    @abstractmethod
    async def start(self) -> None:
        raise NotImplementedError

    @abstractmethod
    async def stop(self, remove: bool = False) -> None:
        raise NotImplementedError

    @abstractmethod
    async def exec_command(self, command: str, timeout_sec: int = 30) -> CommandResult:
        raise NotImplementedError

    @abstractmethod
    async def read_file(self, rel_path: str, start_line: int = 1, end_line: int | None = None) -> tuple[bool, str]:
        raise NotImplementedError

    @abstractmethod
    async def write_file(self, rel_path: str, content: str) -> tuple[bool, str]:
        raise NotImplementedError

    @abstractmethod
    async def edit_file(self, rel_path: str, old_str: str, new_str: str) -> tuple[bool, str]:
        raise NotImplementedError

    @abstractmethod
    async def search(self, query: str, glob: str = "*") -> tuple[bool, str]:
        raise NotImplementedError

    @abstractmethod
    async def git_diff(self) -> str:
        raise NotImplementedError
