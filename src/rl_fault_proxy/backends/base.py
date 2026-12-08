from typing import Protocol


class Backend(Protocol):
    def execute(self, manifest: dict) -> dict: ...
