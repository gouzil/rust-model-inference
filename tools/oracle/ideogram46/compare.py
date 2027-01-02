"""Compare the Ideogram 4.6 Oracle trace with a Rust parity trace.

Discrete contracts (token ids, shapes) must match exactly. Floating-point
checkpoints use fixed relative-L2 bounds; lossy paths (BF16 oracle, VAE, image
output) use looser bounds rather than bit-exact comparison.
"""
import argparse
import json
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("Ideogram 4.6 verification requires assertions")

F32_BOUNDS = {
    "ideogram46.text.features": 0.005,
    "ideogram46.vae.mean": 0.005,
    "ideogram46.reference.": 0.005,
    "ideogram46.velocity.": 0.01,
    "ideogram46.latent.": 0.01,
    "z_image.vae.mapped_latent": 0.005,
    "z_image.vae.rgb_channels": 0.02,
}
BF16_SCALE = 8.0
EXACT_RELATIVE = {"ideogram46.noise": 1e-6}


def load_trace(directory: Path):
    records = []
    for line in (directory / "trace.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def bound_for(name: str, dtype: str):
    for prefix, bound in F32_BOUNDS.items():
        if name.startswith(prefix):
            return bound * (BF16_SCALE if dtype == "bf16" else 1.0)
    return None


def compare(reference, actual, dtype="f32"):
    expected = []
    for directory in reference:
        expected.extend(load_trace(directory))
    observed = load_trace(actual)
    by_name = {}
    for record in observed:
        by_name.setdefault(record["name"], []).append(record)
    metrics = []
    for record in expected:
        name = record["name"]
        candidates = by_name.get(name, [])
        occurrence = record.get("occurrence", 0)
        if occurrence >= len(candidates):
            raise AssertionError(f"missing Rust checkpoint {name} occurrence {occurrence}")
        actual_record = candidates[occurrence]
        if "token_ids" in record:
            if list(record["token_ids"]) != list(actual_record.get("token_ids", [])):
                raise AssertionError(f"token ids mismatch for {name}")
            metrics.append(dict(name=name, occurrence=occurrence, criterion="exact_ids", passed=True))
            continue
        if list(record["shape"]) != list(actual_record["shape"]):
            raise AssertionError(
                f"shape mismatch for {name}: {record['shape']} != {actual_record['shape']}"
            )
        x = np.fromfile(record["binary_path"], dtype="<f4")
        y = np.fromfile(actual_record["binary_path"], dtype="<f4")
        if x.shape != y.shape or len(x) != record["len"]:
            raise AssertionError(f"payload length mismatch for {name}")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise AssertionError(f"non-finite values in {name}")
        delta = y.astype(np.float64) - x.astype(np.float64)
        norm = float(np.linalg.norm(x.astype(np.float64)))
        rel = float(np.linalg.norm(delta) / max(norm, 1e-30))
        max_abs = float(np.max(np.abs(delta)))
        if name in EXACT_RELATIVE:
            bound = EXACT_RELATIVE[name]
            criterion = f"relative_l2 <= {bound:g}"
        else:
            bound = bound_for(name, dtype)
            if bound is None:
                raise AssertionError(f"no acceptance bound for checkpoint {name}")
            criterion = f"relative_l2 <= {bound:g}"
        metrics.append(
            dict(
                name=name,
                occurrence=occurrence,
                relative_l2=rel,
                max_absolute=max_abs,
                criterion=criterion,
                passed=bool(rel <= bound),
            )
        )
    return metrics


def compare_images(oracle_path: Path, actual_path: Path, min_psnr=28.0):
    from PIL import Image

    oracle = np.asarray(Image.open(oracle_path).convert("RGB"), dtype=np.float64)
    actual = np.asarray(Image.open(actual_path).convert("RGB"), dtype=np.float64)
    if oracle.shape != actual.shape:
        raise AssertionError(f"image size mismatch: {oracle.shape} != {actual.shape}")
    delta = actual - oracle
    mae = float(np.mean(np.abs(delta)))
    rmse = float(np.sqrt(np.mean(delta * delta)))
    psnr = float(20.0 * np.log10(255.0 / max(rmse, 1e-12)))
    return dict(
        mae=mae,
        rmse=rmse,
        psnr=psnr,
        max_absolute=float(np.max(np.abs(delta))),
        criterion=f"psnr >= {min_psnr:g}",
        passed=bool(psnr >= min_psnr),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, nargs="+", help="Oracle trace directories")
    parser.add_argument("actual", type=Path, help="Rust parity trace directory or trace file")
    parser.add_argument("--dtype", choices=["f32", "bf16"], default="f32")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--image-oracle", type=Path)
    parser.add_argument("--image-actual", type=Path)
    parser.add_argument("--min-psnr", type=float, default=28.0)
    args = parser.parse_args()
    actual = args.actual.parent if args.actual.is_file() else args.actual
    metrics = compare(args.reference, actual, args.dtype)
    report = dict(checkpoints=metrics)
    if args.image_oracle or args.image_actual:
        if not (args.image_oracle and args.image_actual):
            parser.error("supply both --image-oracle and --image-actual")
        report["image"] = compare_images(args.image_oracle, args.image_actual, args.min_psnr)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    failures = [m for m in metrics if not m["passed"]]
    if failures:
        raise SystemExit("first failed checkpoint: " + json.dumps(failures[0]))
    if "image" in report and not report["image"]["passed"]:
        raise SystemExit("image comparison failed: " + json.dumps(report["image"]))
    print(f"PASS: {len(metrics)} checkpoint invocations")
    for name in [
        "ideogram46.text.features",
        "ideogram46.reference.0",
        "ideogram46.velocity.0",
        "ideogram46.latent.0",
        "z_image.vae.rgb_channels",
    ]:
        selected = [m for m in metrics if m["name"] == name]
        if selected:
            print(name, "max relative-L2", max(m["relative_l2"] for m in selected))
    if "image" in report:
        image = report["image"]
        print(f"image MAE={image['mae']:.3f} PSNR={image['psnr']:.2f}dB")


if __name__ == "__main__":
    main()
