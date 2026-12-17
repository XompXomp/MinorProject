"""Download TrashNet, RealWaste, torchvision backbones, YOLO11n, and OpenCLIP ViT-B-32.

Run standalone with network access so all downstream training, evaluation, and
dashboard execution remain strictly offline inside Stage2/.
"""
from __future__ import annotations

import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

STAGE2_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = STAGE2_ROOT / "data"
WEIGHTS_DIR = STAGE2_ROOT / "weights"
TORCH_HOME = WEIGHTS_DIR / "torch"
HF_HOME = WEIGHTS_DIR / "hf"

os.environ["TORCH_HOME"] = str(TORCH_HOME)
os.environ["HF_HOME"] = str(HF_HOME)
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import open_clip
import torchvision.models as models
from ultralytics import YOLO


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"Already downloaded: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"Downloading {url} -> {dest}...")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X) Python/3.10"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out)
    print(f"Saved {dest} ({dest.stat().st_size / 1e6:.2f} MB)")


def has_images(directory: Path) -> bool:
    if not directory.exists():
        return False
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in directory.rglob("*"):
        if p.suffix.lower() in exts:
            return True
    return False


def download_trashnet() -> None:
    target = DATA_DIR / "trashnet"
    if has_images(target):
        print(f"TrashNet images already present in {target}")
        return
    zip_path = DATA_DIR / "trashnet_dataset_resized.zip"
    urls = [
        "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip",
        "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip",
    ]
    for url in urls:
        try:
            download_file(url, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(target)
            if has_images(target):
                print(f"Extracted TrashNet into {target}")
                return
        except Exception as exc:
            print(f"TrashNet download failed from {url}: {exc}")

    # Fallback via HuggingFace datasets if direct zip fails
    try:
        from huggingface_hub import snapshot_download  # type: ignore

        print("Attempting TrashNet fallback via HuggingFace...")
        snapshot_download(
            repo_id="garythung/trashnet",
            repo_type="dataset",
            local_dir=str(target / "hf_repo"),
        )
    except Exception as exc:
        raise RuntimeError(f"All TrashNet download attempts failed: {exc}") from exc


def download_realwaste() -> None:
    target = DATA_DIR / "realwaste"
    if has_images(target):
        print(f"RealWaste images already present in {target}")
        return
    zip_path = DATA_DIR / "realwaste.zip"
    urls = [
        "https://archive.ics.uci.edu/static/public/908/realwaste.zip",
        "https://github.com/sam-single/realwaste/archive/refs/heads/main.zip",
    ]
    for url in urls:
        try:
            download_file(url, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(target)
            if has_images(target):
                print(f"Extracted RealWaste into {target}")
                return
        except Exception as exc:
            print(f"RealWaste download failed from {url}: {exc}")
            if zip_path.exists():
                zip_path.unlink()
    raise RuntimeError("All RealWaste download attempts failed.")


def download_torch_backbones() -> None:
    TORCH_HOME.mkdir(parents=True, exist_ok=True)
    specs = [
        ("mobilenet_v3_small", lambda: models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)),
        ("shufflenet_v2_x1_0", lambda: models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.DEFAULT)),
        ("resnet18", lambda: models.resnet18(weights=models.ResNet18_Weights.DEFAULT)),
        ("mobilenet_v3_large", lambda: models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)),
        ("convnext_tiny", lambda: models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)),
    ]
    for name, fn in specs:
        print(f"Caching torchvision pretrained weights: {name}...")
        _ = fn()


def download_yolo11n() -> None:
    dst = WEIGHTS_DIR / "yolo11n.pt"
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"YOLO11n already cached at {dst}")
        return
    print("Downloading YOLO11n weights...")
    model = YOLO("yolo11n.pt")
    src = Path(model.ckpt_path) if getattr(model, "ckpt_path", None) else Path("yolo11n.pt")
    if src.exists() and src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    elif Path("yolo11n.pt").exists():
        shutil.move("yolo11n.pt", dst)
    print(f"YOLO11n saved to {dst}")


def download_openclip() -> None:
    HF_HOME.mkdir(parents=True, exist_ok=True)
    print("Caching OpenCLIP ViT-B-32 (laion2b_s34b_b79k)...")
    try:
        _model, _, _preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k"
        )
        print("OpenCLIP ViT-B-32 (laion2b_s34b_b79k) ready.")
    except Exception as exc:
        print(f"laion2b_s34b_b79k failed ({exc}), trying openai...")
        _model, _, _preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        print("OpenCLIP ViT-B-32 (openai) ready.")


def main() -> None:
    download_trashnet()
    download_realwaste()
    download_torch_backbones()
    download_yolo11n()
    download_openclip()
    print("All Stage 2 datasets and pretrained assets downloaded successfully.")


if __name__ == "__main__":
    main()
