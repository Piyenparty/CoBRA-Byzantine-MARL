"""Run the original training entrypoint with Sacred/Python 3.8 compatibility."""
import pathlib
import pprint
import runpy
import sys

import sacred.commands

# Sacred 0.7.5 calls a private pprint API whose signature changed in Python 3.8.
# Python 3 strings need no Python 2 unicode-prefix formatting override.
sacred.commands.PRINTER = pprint.PrettyPrinter()

entry = pathlib.Path(__file__).resolve().parents[1] / "pymarl2_BC/src/main.py"
sys.path.insert(0, str(entry.parent))
sys.argv[0] = str(entry)
runpy.run_path(str(entry), run_name="__main__")
