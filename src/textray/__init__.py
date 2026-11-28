"""textray: Interactive diagnostic visualizations and leakage auditing for binary text classification."""

from textray.core.analyzer import TextRay, analyze
from textray.core.result import DiagnosticResult, DiagnosticWarning
from textray.datasets.synthetic import make_leaky_dataset

__version__ = "0.1.0"

__all__ = [
    "DiagnosticResult",
    "DiagnosticWarning",
    "TextRay",
    "__version__",
    "analyze",
    "make_leaky_dataset",
]
