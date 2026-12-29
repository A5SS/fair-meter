import json
import re
from pathlib import Path

import pytest

WEB = Path(__file__).parents[1] / "web"
PAGES = ["index.html", "estimate.html"]


@pytest.fixture(scope="module")
def home():
    return json.loads((WEB / "data" / "home.json").read_text())


@pytest.fixture(scope="module")
def english():
    source = (WEB / "js" / "english.js").read_text()
    return dict(re.findall(r'^  "?([\w.]+)"?: ["\'](.*)["\'],$', source, re.M))


@pytest.mark.parametrize("page", PAGES)
def test_every_text_has_an_english_version(page, english):
    keys = re.findall(r'data-(?:t|hint|title)="([^"]+)"', (WEB / page).read_text())
    assert keys
    assert not [key for key in keys if not english.get(key)]


def test_quoted_numbers_match_the_results(home, english):
    final = next(row for row in home["benchmark"] if row["model"] == "Final blend")
    district = next(row for row in home["district"] if row["model"] == "Final blend")
    held = next(row["held"] for row in home["calibration"] if row["promised"] == 0.8)
    first, second = (price * home["problem"]["example"]["area"] for price in home["problem"]["example"]["meter"])
    quoted = [
        f"{home['raw']:,}",
        f"{home['sales']:,}",
        f"{home['test']:,}",
        f"{home['problem']['pairs']:,}",
        f"{final['median_error']:.1%}",
        f"{final['r2']:.3f}",
        f"{district['median_error']:.1%}",
        f"{district['r2']:.3f}",
        f"{held:.1%}",
        f"{home['tiers'][0]['median_error']:.1%}",
        f"{home['tiers'][3]['median_error']:.1%}",
        *(f"{price:,}" for price in home["example"]["range"]),
    ]
    arabic, translated = (WEB / "index.html").read_text(), " ".join(english.values())
    assert not [number for number in quoted if number not in arabic]
    assert not [number for number in quoted[:-2] if number not in translated]
    assert round((first - second) / 1000) == 360


def test_every_city_file_is_complete():
    index = json.loads((WEB / "data" / "cities.json").read_text())
    for city in index["cities"]:
        places = json.loads((WEB / "data" / "cities" / f"{city['id']}.json").read_text())
        assert sorted(places) == city["districts"]
        assert all(city["city"]) and all(city["region"])
        for uses in places.values():
            for place in uses.values():
                assert len(place["meter"]) == len(index["areas"])
                assert all(
                    low <= mid <= high
                    for low, mid, high in zip(place["low"], place["meter"], place["high"], strict=True)
                )
