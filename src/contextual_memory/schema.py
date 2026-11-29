import json
from dataclasses import dataclass
from pathlib import Path

CONDITIONS = ("neutral", "compatible", "competing")


@dataclass(frozen=True)
class Memory:
    id: str
    text: str
    context: str

    def __post_init__(self) -> None:
        values = (self.id, self.text, self.context)
        if not all(isinstance(value, str) and value.strip() for value in values):
            raise ValueError("Memory id, text, and context must be nonempty strings")


@dataclass(frozen=True)
class Case:
    case_id: str
    cue: str
    target: Memory
    competitor: Memory
    neutral_context: str
    compatible_context: str
    competing_context: str

    def __post_init__(self) -> None:
        nonempty = (self.case_id, self.cue, self.compatible_context, self.competing_context)
        if not all(isinstance(value, str) and value.strip() for value in nonempty):
            raise ValueError("Case id, cue, and non-neutral contexts must be nonempty strings")
        if self.neutral_context != "":
            raise ValueError(f"{self.case_id}: neutral_context must be empty")
        if self.target.id == self.competitor.id or self.target.text == self.competitor.text:
            raise ValueError(f"{self.case_id}: candidate ids and texts must be distinct")
        if self.compatible_context.strip() == self.competing_context.strip():
            raise ValueError(f"{self.case_id}: compatible and competing contexts must differ")

    @property
    def trials(self) -> tuple[tuple[str, str], ...]:
        contexts = (self.neutral_context, self.compatible_context, self.competing_context)
        return tuple(zip(CONDITIONS, contexts))


def load_cases(path: Path) -> list[Case]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Dataset must be a nonempty list of cases")

    cases = []
    for item in data:
        fields = dict(item)
        fields["target"] = Memory(**fields["target"])
        fields["competitor"] = Memory(**fields["competitor"])
        cases.append(Case(**fields))

    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Case ids must be unique")
    return cases
