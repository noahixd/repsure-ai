"""RepSure AI core package with lazy imports for lightweight tooling."""

from .types import AnalysisResult, Exercise, PoseFrame

__all__ = ["AnalysisResult", "Exercise", "MoveSenseAnalyzer", "PoseFrame"]


def __getattr__(name: str):
    if name == "MoveSenseAnalyzer":
        from .analyzer import MoveSenseAnalyzer

        return MoveSenseAnalyzer
    raise AttributeError(name)
