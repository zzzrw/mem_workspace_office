from __future__ import annotations

import pytest

from mem_demo.benchmarks.workbuddy_office.hg_preflight import validate_hg_preflight


def test_unconfigured_conditions_fail_before_trial_allocation():
    validate_hg_preflight(None, env={})
    with pytest.raises(RuntimeError, match="WB_OFFICE_MEMORY_BASE_URL"):
        validate_hg_preflight("C", env={})
    with pytest.raises(RuntimeError, match="WB_OFFICE_JEV_BASE_URL"):
        validate_hg_preflight("A", env={
            "WB_OFFICE_MEMORY_BASE_URL": "https://api.deepseek.com",
            "WB_OFFICE_MEMORY_MODEL": "deepseek-flash",
            "WB_OFFICE_MEMORY_API_KEY": "private",
        })

    with pytest.raises(RuntimeError, match="approved TypeSafe"):
        validate_hg_preflight("A", env={
            "WB_OFFICE_MEMORY_BASE_URL": "https://api.deepseek.com",
            "WB_OFFICE_MEMORY_MODEL": "deepseek-chat",
            "WB_OFFICE_MEMORY_API_KEY": "private",
            "WB_OFFICE_JEV_BASE_URL": "https://api.site",
            "WB_OFFICE_JEV_API_KEY": "private",
            "WB_OFFICE_JEV_PATH": "v1/systemone",
            "WB_OFFICE_JEV_API_FORMAT": "cloudflare_clef",
        })


def test_strict_schema_client_passes_preflight():
    validate_hg_preflight("C", env={
        "WB_OFFICE_MEMORY_BASE_URL": "https://api.deepseek.com",
        "WB_OFFICE_MEMORY_MODEL": "deepseek-chat",
        "WB_OFFICE_MEMORY_API_KEY": "private",
    })
