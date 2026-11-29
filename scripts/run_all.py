"""Run all five laboratory experiments in the required order."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lab01_knn import run as run_lab01
from src.lab02_linear_models import run as run_lab02
from src.lab03_decision_tree import run as run_lab03
from src.lab04_random_forest import run as run_lab04
from src.lab05_gradient_boosting import run as run_lab05


def main() -> None:
    for number, runner in enumerate(
        [run_lab01, run_lab02, run_lab03, run_lab04, run_lab05], start=1
    ):
        print(f"Running laboratory work {number} ...")
        rows = runner()
        print(f"Saved {len(rows)} result rows.")


if __name__ == "__main__":
    main()

