"""Safe tool contracts, registry, executor, and built-in tools."""

from .base import HarnessTool, ToolContext
from .builtins import (
    ListWorkspaceTool,
    ReadFileTool,
    WriteArtifactTool,
    WriteMarkdownReportTool,
    build_builtin_tools,
)
from .erp import ErpAnalysisTool
from .executor import ToolExecutor
from .matlab import InspectEegDatasetTool, MatlabRunner
from .preprocessing import PreprocessContinuousEegTool
from .registry import DuplicateToolError, ToolRegistry
from .results import ParseResultTableTool
from .workbench import (
    InspectEegBundleTool,
    RecommendAnalysisConfigTool,
    RenderEegWindowTool,
    build_workbench_tools,
    require_approved_review,
)

__all__ = [
    "DuplicateToolError",
    "ErpAnalysisTool",
    "HarnessTool",
    "InspectEegBundleTool",
    "InspectEegDatasetTool",
    "ListWorkspaceTool",
    "MatlabRunner",
    "ParseResultTableTool",
    "PreprocessContinuousEegTool",
    "ReadFileTool",
    "RecommendAnalysisConfigTool",
    "RenderEegWindowTool",
    "ToolContext",
    "ToolExecutor",
    "ToolRegistry",
    "WriteArtifactTool",
    "WriteMarkdownReportTool",
    "build_builtin_tools",
    "build_workbench_tools",
    "require_approved_review",
]
