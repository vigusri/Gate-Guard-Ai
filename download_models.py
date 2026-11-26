from pathlib import Path
import shutil
import tempfile
import zipfile

import requests


MODEL_NAME = "buffalo_l"
MODEL_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
SUPPORTED_ONNX = {"det_10g.onnx", "w600k_r50.onnx"}


def _sanitize_target(target_dir: Path) -> list[Path]:
    for onnx_file in target_dir.glob("*.onnx"):
        if onnx_file.name not in SUPPORTED_ONNX:
            onnx_file.rename(target_dir / f"{onnx_file.stem}.disabled")
    return [p for p in target_dir.glob("*.onnx") if p.name in SUPPORTED_ONNX]


def main() -> None:
    model_root = Path.home() / ".insightface" / "models"
    target_dir = model_root / MODEL_NAME
    target_dir.mkdir(parents=True, exist_ok=True)

    existing_onnx = _sanitize_target(target_dir)
    if existing_onnx:
        print(f"Model already present: {target_dir}")
        return

    print(f"Downloading {MODEL_NAME} model pack...")
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / f"{MODEL_NAME}.zip"

        with requests.get(MODEL_URL, stream=True, timeout=120) as response:
            response.raise_for_status()
            with zip_path.open("wb") as fp:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fp.write(chunk)

        print("Extracting model pack...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(model_root)

    # Some archives may nest folder names; normalize by moving ONNX files if needed.
    if not list(target_dir.glob("*.onnx")):
        for root_onnx in model_root.glob("*.onnx"):
            shutil.move(str(root_onnx), str(target_dir / root_onnx.name))

    if not list(target_dir.glob("*.onnx")):
        nested_dirs = [d for d in model_root.glob(f"{MODEL_NAME}*") if d.is_dir()]
        for nested in nested_dirs:
            if nested == target_dir:
                continue
            for onnx_file in nested.glob("*.onnx"):
                shutil.move(str(onnx_file), str(target_dir / onnx_file.name))

    final_onnx = _sanitize_target(target_dir)
    if not final_onnx:
        raise RuntimeError(f"Model download finished but no ONNX files found in {target_dir}")

    print(f"Model ready: {target_dir} ({len(final_onnx)} onnx files)")


if __name__ == "__main__":
    main()
