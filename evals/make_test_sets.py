"""Day 5: build the fixed test sets and save them to evals/test_sets/.

Run once, from the repo root:
    python evals/make_test_sets.py

It refuses to overwrite existing sets (they must never change). To build a
genuinely new set, add a new name to TEST_SET_RECIPES in evals/test_sets.py.
"""

import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.test_sets import TEST_SEED, TEST_SET_RECIPES, TEST_SETS_DIR, fingerprint, generate

TEST_SETS_DIR.mkdir(parents=True, exist_ok=True)
manifest_path = TEST_SETS_DIR / "manifest.json"
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"files": {}}

for name, (count, changes, about) in TEST_SET_RECIPES.items():
    path = TEST_SETS_DIR / f"{name}.json"
    if path.exists():
        print(f"{name:20s} already exists, left unchanged")
        continue
    scenes = generate(name)
    n_objects = [len(s.objects) for s in scenes]
    path.write_text(json.dumps({
        "name": name,
        "about": about,
        "seed": [TEST_SEED, list(TEST_SET_RECIPES).index(name)],
        "created": date.today().isoformat(),
        "changes_from_training_ranges": {k: list(v) if isinstance(v, tuple) else v for k, v in changes.items()},
        "scenes": [s.to_dict() for s in scenes],
    }, indent=1))
    manifest["files"][path.name] = fingerprint(path)
    print(f"{name:20s} {count:4d} scenes, {min(n_objects)}-{max(n_objects)} objects -> {path.name}")

manifest_path.write_text(json.dumps(manifest, indent=1))
print(f"\nFingerprints saved to {manifest_path}")
