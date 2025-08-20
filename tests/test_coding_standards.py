"""
Test coding standards via black
"""

from subprocess import STDOUT, Popen

import pytest


@pytest.mark.format
def test_ruff_format():
    """Test that code meets black coding standards"""
    p = Popen(["ruff", "format", "--check", "."], stderr=STDOUT)
    p.communicate()
    if p.returncode:
        raise RuntimeError("ruff formatting standards failed.")


@pytest.mark.format
def test_ruff_lint():
    """Test that code meets flak8 coding standards"""
    p = Popen(["ruff", "check", "."], stderr=STDOUT)
    p.communicate()
    if p.returncode:
        raise RuntimeError("ruff linting standards failed.")


if __name__ == "__main__":
    pytest.main(["-m", "format", "--no-cov", "-s"])
