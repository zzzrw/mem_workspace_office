"""Baseline memory adapters for WorkBuddy Bench Office."""

from .acm_core import (
    ACM_TOOL_NAMES,
    ACM_TOOLS,
    ACMContextLLM,
    OfficeACMCore,
)
from .acon_core import (
    ACON_HIST_GUIDELINE_DEFAULT,
    ACON_OBS_GUIDELINE_DEFAULT,
    ACONCompressor,
    OfficeACONCore,
)
from .comem_core import (
    COMEM_PROMPT_V5,
    OfficeCoMemCore,
    OpenAICompatibleSummarizer,
)
from .obs_masking_core import (
    OBS_MASK_DEFAULT_WINDOW,
    OfficeObsMaskingCore,
)

__all__ = [
    "ACM_TOOL_NAMES",
    "ACM_TOOLS",
    "ACMContextLLM",
    "ACON_HIST_GUIDELINE_DEFAULT",
    "ACON_OBS_GUIDELINE_DEFAULT",
    "ACONCompressor",
    "COMEM_PROMPT_V5",
    "OBS_MASK_DEFAULT_WINDOW",
    "OfficeACMCore",
    "OfficeACONCore",
    "OfficeCoMemCore",
    "OfficeObsMaskingCore",
    "OpenAICompatibleSummarizer",
]
