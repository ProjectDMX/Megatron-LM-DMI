# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
import subprocess
import sys
import textwrap

import pytest

# tests/unit_tests/<this file> -> repository root
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Module under test, and a DMI name only that module imports.
_CASES = [
    ("megatron.core.full_cuda_graph", "dmi_prepare_full_iteration_replay"),
    ("pretrain_gpt", "dmi_record_current_microbatch_metadata"),
]


def _run(code, extra_path=None):
    path = [_REPO] + ([str(extra_path)] if extra_path else [])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(path + [os.environ.get("PYTHONPATH", "")]))
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=env,
        cwd=_REPO,
    )


def _stub_integration(root, missing):
    """An installed integration whose modules provide every dmi_* name except `missing`."""
    module = textwrap.dedent(
        f"""
        def __getattr__(name):
            if name == "parse_hook_selection" or (name.startswith("dmi_") and name != {missing!r}):
                return lambda *args, **kwargs: False
            raise AttributeError(name)
        """
    )
    package = root / "dmi_megatron_integration"
    (package / "hooks").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "hooks" / "__init__.py").write_text("")
    (package / "hooks" / "selection.py").write_text(module)
    (package / "schedule_runtime.py").write_text(module)


@pytest.mark.parametrize("module, missing", _CASES)
def test_falls_back_when_the_integration_is_absent(module, missing):
    result = _run(
        f"""
        import sys
        sys.modules["dmi_megatron_integration"] = None
        import {module}
        print("imported")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "imported" in result.stdout


@pytest.mark.parametrize("module, missing", _CASES)
def test_rejects_an_integration_missing_a_name(tmp_path, module, missing):
    _stub_integration(tmp_path, missing)

    result = _run(f"import {module}", extra_path=tmp_path)

    assert result.returncode != 0
    assert missing in result.stderr
