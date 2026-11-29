"""Download the two datasets selected for the laboratory works.

The script keeps only the CSV files used in the project:
``Car_Insurance_Claim.csv`` for classification and ``toyota.csv`` for
regression. Both sources are public Kaggle datasets and do not require an API
token for the download endpoints used here.
"""

from __future__ import annotations

import io
from pathlib import Path
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

DATASETS = {
    "car_insurance.csv": (
        "https://www.kaggle.com/api/v1/datasets/download/"
        "sagnik1511/car-insurance-data",
        "Car_Insurance_Claim.csv",
    ),
    "toyota.csv": (
        "https://www.kaggle.com/api/v1/datasets/download/"
        "adityadesai13/used-car-dataset-ford-and-mercedes",
        "toyota.csv",
    ),
}


def download_member(url: str, member: str, destination: Path) -> None:
    """Download a ZIP archive and extract one member into ``destination``."""
    # Kaggle returns 404 to generic browser user agents on this API endpoint.
    request = urllib.request.Request(url, headers={"User-Agent": "kaggle-api-v1.7.4"})
    with urllib.request.urlopen(request, timeout=120) as response:
        archive = io.BytesIO(response.read())
    with zipfile.ZipFile(archive) as zip_file:
        with zip_file.open(member) as source, destination.open("wb") as target:
            target.write(source.read())


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for filename, (url, member) in DATASETS.items():
        destination = RAW_DIR / filename
        if destination.exists():
            print(f"Already present: {destination.relative_to(ROOT)}")
            continue
        print(f"Downloading {filename} ...")
        download_member(url, member, destination)
        print(f"Saved: {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

