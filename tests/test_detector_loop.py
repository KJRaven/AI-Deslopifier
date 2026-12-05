from deslopifier.detectors import DetectorScore
from deslopifier.filters import LLMRewriteFilter
from deslopifier.pipeline import Pipeline


class FakeLLM:
    def __init__(self):
        self.n = 0

    async def complete(self, system, prompt, *, temperature=0.8):
        self.n += 1
        return f"{prompt} v{self.n}"


class TableDetector:
    """Scores by the last version tag in the text."""

    name = "fake"

    def __init__(self, table, default=0.9):
        self.table = table
        self.default = default

    async def score(self, text):
        tag = text.split()[-1]
        return DetectorScore(self.name, self.table.get(tag, self.default))


async def test_stops_once_detector_passes():
    llm = FakeLLM()
    det = TableDetector({"v2": 0.2})
    result = await Pipeline([LLMRewriteFilter(llm)], rounds=5, detectors=[det]).run("text start")
    assert result.passed is True
    assert result.rounds == 2
    assert result.text.endswith("v2")
    assert len(result.scores) == 3  # input + 2 rounds


async def test_already_human_input_untouched():
    llm = FakeLLM()
    det = TableDetector({"start": 0.1})
    result = await Pipeline([LLMRewriteFilter(llm)], rounds=3, detectors=[det]).run("text start")
    assert result.passed is True and result.rounds == 0
    assert result.text == "text start" and llm.n == 0


async def test_returns_best_round_when_never_passing():
    llm = FakeLLM()
    det = TableDetector({"start": 0.95, "v1": 0.6, "v2": 0.8, "v3": 0.7})
    result = await Pipeline([LLMRewriteFilter(llm)], rounds=3, detectors=[det]).run("text start")
    assert result.passed is False
    assert result.rounds == 3
    assert result.text.endswith("v1")


async def test_all_detectors_must_pass():
    llm = FakeLLM()
    a = TableDetector({"v1": 0.1, "v2": 0.1})
    b = TableDetector({"v1": 0.7, "v2": 0.3})
    result = await Pipeline([LLMRewriteFilter(llm)], rounds=4, detectors=[a, b]).run("x start")
    assert result.rounds == 2 and result.passed
