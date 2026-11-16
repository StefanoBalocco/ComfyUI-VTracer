"""Register the custom node folder as package `vtracer_node` for the tests."""
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if "vtracer_node" not in sys.modules:
    package = types.ModuleType("vtracer_node")
    package.__path__ = [str(ROOT)]
    sys.modules["vtracer_node"] = package
