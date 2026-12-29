import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SOURCES = ROOT / "data" / "sources.json"
API = "https://open.data.gov.sa/data/api"
ATTEMPTS = 4
PAUSE_SECONDS = 8


def curl(url: str) -> bytes:
    command = ["curl", "-sS", "--fail", "--max-time", "120", "-H", "Accept: application/json", url]
    for attempt in range(1, ATTEMPTS + 1):
        body = subprocess.run(command, check=True, capture_output=True).stdout
        if not body.startswith(b"<html"):
            return body
        time.sleep(PAUSE_SECONDS * attempt)
    raise ConnectionError("the platform refused the request")


def csv_resource(dataset_id: str) -> dict | None:
    body = curl(f"{API}/datasets/resources?dataset={dataset_id}&version=-1")
    resources = json.loads(body).get("resources") or []
    return next((r for r in resources if r["format"] == "CSV"), None)


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for dataset_id in json.loads(SOURCES.read_text()):
        target = RAW / f"{dataset_id}.csv"
        if target.exists():
            continue
        try:
            resource = csv_resource(dataset_id)
            if not resource:
                print(f"{dataset_id}  no CSV file", flush=True)
                continue
            target.write_bytes(curl(f"{API}/v1/datasets/{dataset_id}/resources/{resource['id']}/download"))
        except (ConnectionError, subprocess.CalledProcessError) as error:
            print(f"{dataset_id}  {error}", flush=True)
            continue
        print(f"{dataset_id}  {target.stat().st_size / 1e6:.1f} MB  {resource.get('descriptionEn')}", flush=True)


if __name__ == "__main__":
    main()
