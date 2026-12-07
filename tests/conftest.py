import importlib
import os
import sys
import types

_PLUGIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The plugin lives under a directory name that is not a Python identifier and
# imports its siblings relatively, so register it as a package and alias the
# modules the tests use by their bare names.
sys.path.insert(0, os.path.abspath(os.path.join(_PLUGIN_DIR, "..", "..")))
if "comfyui_gguf" not in sys.modules:
    _package = types.ModuleType("comfyui_gguf")
    _package.__path__ = [_PLUGIN_DIR]
    sys.modules["comfyui_gguf"] = _package
    for _name in ("dequant", "loader", "ops"):
        sys.modules.setdefault(_name, importlib.import_module(f"comfyui_gguf.{_name}"))
