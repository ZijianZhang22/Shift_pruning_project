"""Read-only access to the exact original Fisher OOD experiment."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ood_fisher"))
import evaluate as E
import run_recovery as R


def read(path):
    return json.loads(Path(path).read_text())


def locked(original):
    original = Path(original).resolve()
    inputs = original / "repo_matched_inputs.json.gz"
    manifest_path = original / "ood/eval_manifest.json.gz"
    cfg = read(original / "mmlu/config.json")
    ev = read(original / "ood/eval_config.json")
    assert cfg["model_revision"] == R.REV and cfg["steps"] == 400 and cfg["seed"] == 42
    assert cfg["shift_weight"] == .1 and cfg["test_limit"] == 600
    assert E.sha_file(inputs) == cfg["inputs_sha256"] == ev["inputs_sha256"]
    assert E.sha_file(manifest_path) == ev["manifest_sha256"]
    with gzip.open(inputs, "rt") as f:
        archive = json.load(f)
    with gzip.open(manifest_path, "rt") as f:
        manifest = json.load(f)
    mask = archive["masks"]["repo_group_matched"]
    assert hashlib.sha256(json.dumps(mask).encode()).hexdigest() == ev["mask_sha256"]
    assert len(archive["test"]) == 600 and len(archive["mc"]["train"]) == 1024
    assert manifest["spec"]["model_revision"] == R.REV
    for arm, relative in E.ARM_FOLDERS.items():
        summary = original / "mmlu" / relative / "summary.json"
        assert E.sha_file(summary) == ev["sources"][arm]["summary_sha256"]
    return archive, mask, manifest, ev


def verify_adapter(original, ev, arm):
    adapter = original / "mmlu" / E.ARM_FOLDERS[arm] / "adapter"
    expected = ev["sources"][arm]["adapter"]
    assert any(name in expected for name in ("adapter_model.bin", "adapter_model.safetensors"))
    actual = {f.name: E.sha_file(f) for f in sorted(adapter.iterdir()) if f.is_file()}
    assert expected == actual, f"Adapter differs from the original experiment: {arm}"
    return actual
