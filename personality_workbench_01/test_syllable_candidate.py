"""Compatibility entry point for the syllable-candidate unittest module."""

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent / "tests"))

from test_syllable_candidates import SyllableCandidateTests


__all__ = ["SyllableCandidateTests"]