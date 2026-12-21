# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
import subprocess
import sys
import textwrap

# tests/unit_tests/pipeline_parallel/<this file> -> repository root
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _run(code, extra_path=None):
    path = [_REPO] + ([str(extra_path)] if extra_path else [])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(path + [os.environ.get("PYTHONPATH", "")]))
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, env=env
    )


def test_schedules_fall_back_when_the_integration_is_absent():
    result = _run(
        """
        import sys
        sys.modules["dmi_megatron_integration"] = None
        import megatron.core.pipeline_parallel.schedules as schedules
        assert schedules.dmi_d2h_windows_active() is False
        print("stub")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "stub" in result.stdout


def test_schedules_reject_an_integration_missing_a_hook(tmp_path):
    package = tmp_path / "dmi_megatron_integration"
    package.mkdir()
    (package / "__init__.py").write_text("")
    # Provides every name except one the schedules need.
    (package / "schedule_runtime.py").write_text(
        textwrap.dedent(
            """
            def __getattr__(name):
                if not name.startswith("dmi_") or name == "dmi_set_current_event":
                    raise AttributeError(name)
                return lambda *args, **kwargs: False
            """
        )
    )

    result = _run("import megatron.core.pipeline_parallel.schedules", extra_path=tmp_path)

    assert result.returncode != 0
    assert "dmi_set_current_event" in result.stderr
