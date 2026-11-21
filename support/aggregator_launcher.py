"""Load the unchanged aggregator and configure only its two CSV log paths."""
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "biscotti/DistSys/our_defense_aggregator.py"


def load_aggregator():
    spec = importlib.util.spec_from_file_location("cobra_original_aggregator", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = Path(os.environ.get("COBRA_AGGREGATOR_LOG_DIR",
                                 str(ROOT / "support/runtime/author-output")))
    output.mkdir(parents=True, exist_ok=True)
    module.HDBSCAN_LOG = str(output / "hdbscan_log.csv")
    module.DETECTION_LOG = str(output / "detection_filter_log.csv")
    return module


if __name__ == "__main__":
    aggregator = load_aggregator()
    if sys.argv[1:] == ["--check"]:
        print("Original aggregator loaded; log paths:", aggregator.HDBSCAN_LOG,
              aggregator.DETECTION_LOG)
    else:
        sys.argv[0] = str(SOURCE)
        aggregator.main()
