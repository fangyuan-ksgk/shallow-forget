"""Use a distinct output prefix for the separate mastery-controlled runs."""

import os, runpy, sys
from pathlib import Path

os.environ["MASTERY"] = "1"
sys.argv = sys.argv[1:]
assert sys.argv[0] in ["transfer.py", "diagnose.py", "joint4.py", "solo.py", "budget.py"]
runpy.run_path(str(Path(__file__).parent / sys.argv[0]), run_name="__main__")
