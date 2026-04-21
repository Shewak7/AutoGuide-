"""
tools/proposal_tools.py
────────────────────────
Re-exports Tool 7 (Proposal Extraction Tool) and
Tool 8 (Architecture Graph Builder Tool) from
tools/repository_tools.py so that agents that import
from this module path don't get a ModuleNotFoundError.

Both tools are defined in repository_tools.py because they
share internal helpers (_call_groq_llm, _parse, etc.).
This file is a thin compatibility shim — do not duplicate
the implementation here.
"""

from tools.repository_tools import (  # noqa: F401
    proposal_extraction_tool,
    architecture_graph_builder_tool,
)

__all__ = [
    "proposal_extraction_tool",
    "architecture_graph_builder_tool",
]