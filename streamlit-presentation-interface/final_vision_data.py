from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import pandas as pd


APP_ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_TRANSLATIONS = {
    "can": "Lata",
    "foam": "Espuma / Icopor",
    "plastic": "Plástico",
    "plastic bottle": "Botella plástica",
    "unknown": "Desconocido",
}

CLASS_COLORS = ["#3b82f6", "#2dd4bf", "#f59e0b", "#a3e635", "#94a3b8", "#f472b6", "#c084fc"]

FALLBACK_CLASSES = ["can", "foam", "plastic", "plastic bottle", "unknown"]


def locate_final_vision() -> Path:
    """Find Final-vision as parent, sibling, child, or explicit FINAL_VISION_DIR."""
    candidates: list[Path] = []
    env_dir = os.getenv("FINAL_VISION_DIR")
    if env_dir:
        candidates.append(Path(env_dir))

    candidates.extend(
        [
            APP_ROOT.parent,
            APP_ROOT.parent / "Final-vision",
            APP_ROOT / "Final-vision",
            Path.cwd(),
            Path.cwd().parent,
            Path.cwd().parent / "Final-vision",
        ]
    )

    for candidate in candidates:
        candidate = candidate.expanduser()
        if (candidate / "resultados" / "results.csv").exists() or (candidate / "marine-debris-yolo").exists():
            return candidate.resolve()

    searched = "\n".join(f"- {path}" for path in candidates)
    raise FileNotFoundError(
        "No se encontro Final-vision. Define FINAL_VISION_DIR, deja ambos proyectos como carpetas hermanas "
        "o ubica esta app dentro de Final-vision.\n"
        f"Rutas revisadas:\n{searched}"
    )


def read_class_names(data_yaml: Path) -> list[str]:
    if not data_yaml.exists():
        return FALLBACK_CLASSES

    names: dict[int, str] = {}
    in_names = False
    for raw_line in data_yaml.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "names:":
            in_names = True
            continue
        if in_names and raw_line[:1] not in {" ", "\t"}:
            break
        if in_names and ":" in stripped:
            key, value = stripped.split(":", 1)
            try:
                names[int(key.strip())] = value.strip().strip("'\"")
            except ValueError:
                continue

    if not names:
        return FALLBACK_CLASSES
    return [name for _, name in sorted(names.items())]


def read_simple_yaml(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}

    data: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        if raw_line[:1] in {" ", "\t"}:
            continue
        data[key.strip()] = value.strip().strip("'\"")
    return data


def image_files(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def glob_images(path: Path, pattern: str = "*") -> list[Path]:
    if not path.exists():
        return []
    return sorted(p for p in path.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def count_labels(path: Path) -> dict[str, object]:
    files = sorted(path.glob("*.txt")) if path.exists() else []
    class_counts: Counter[int] = Counter()
    annotated_images = 0
    object_count = 0

    for label_file in files:
        lines = [line.strip() for line in label_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            annotated_images += 1
        for line in lines:
            try:
                class_id = int(float(line.split()[0]))
            except (IndexError, ValueError):
                continue
            class_counts[class_id] += 1
            object_count += 1

    return {
        "label_files": len(files),
        "annotated_images": annotated_images,
        "objects": object_count,
        "class_counts": dict(class_counts),
    }


def build_dataset_stats(dataset_dir: Path, class_names: list[str]) -> dict[str, object]:
    splits: dict[str, dict[str, object]] = {}
    total_class_counts: Counter[int] = Counter()

    for split in ("train", "val"):
        images = image_files(dataset_dir / "images" / split)
        labels = count_labels(dataset_dir / "labels" / split)
        total_class_counts.update(labels["class_counts"])
        splits[split] = {
            "images": len(images),
            "label_files": labels["label_files"],
            "annotated_images": labels["annotated_images"],
            "objects": labels["objects"],
            "class_counts": labels["class_counts"],
        }

    class_distribution = [
        {
            "ID": class_id,
            "Clase": class_name,
            "Traduccion": CLASS_TRANSLATIONS.get(class_name, class_name.title()),
            "Objetos": int(total_class_counts.get(class_id, 0)),
        }
        for class_id, class_name in enumerate(class_names)
    ]

    return {
        "splits": splits,
        "total_images": sum(int(split["images"]) for split in splits.values()),
        "total_objects": sum(int(split["objects"]) for split in splits.values()),
        "total_label_files": sum(int(split["label_files"]) for split in splits.values()),
        "class_distribution": class_distribution,
    }


def find_results_dir(final_root: Path) -> Path:
    env_dir = os.getenv("FINAL_VISION_RESULTS_DIR")
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))

    candidates.append(final_root / "resultados")
    detect_root = final_root / "runs" / "detect"
    if detect_root.exists():
        run_dirs = [path for path in detect_root.iterdir() if path.is_dir()]
        run_dirs.sort(key=lambda path: (path / "results.csv").stat().st_mtime if (path / "results.csv").exists() else 0, reverse=True)
        candidates.extend(run_dirs)

    for candidate in candidates:
        candidate = candidate.expanduser()
        if (candidate / "results.csv").exists():
            return candidate.resolve()

    raise FileNotFoundError("No se encontro results.csv en Final-vision/resultados ni en runs/detect.")


def find_args_file(final_root: Path, results_dir: Path) -> Path | None:
    candidates = [
        results_dir / "args.yaml",
        final_root / "runs" / "detect" / "marine_debris_test" / "args.yaml",
    ]

    detect_root = final_root / "runs" / "detect"
    if detect_root.exists():
        run_dirs = [path for path in detect_root.iterdir() if path.is_dir() and (path / "args.yaml").exists()]
        run_dirs.sort(key=lambda path: (path / "args.yaml").stat().st_mtime, reverse=True)
        candidates.extend(path / "args.yaml" for path in run_dirs)

    for candidate in candidates:
        if candidate and candidate.exists():
            return candidate.resolve()
    return None


def first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path and path.exists() and path.is_file():
            return path.resolve()
    return None


def validation_pairs(results_dir: Path, final_root: Path) -> list[dict[str, Path]]:
    source_dirs = [results_dir, final_root / "runs" / "detect" / "val"]
    pairs: list[dict[str, Path]] = []
    for source_dir in source_dirs:
        for pred in glob_images(source_dir, "val_batch*_pred.*"):
            labels = source_dir / pred.name.replace("_pred", "_labels")
            if labels.exists():
                pairs.append({"labels": labels.resolve(), "pred": pred.resolve()})
        if pairs:
            return pairs
    return pairs


def prediction_images(final_root: Path) -> list[Path]:
    predict_dir = final_root / "runs" / "detect" / "predict"
    return [path.resolve() for path in image_files(predict_dir)]


def build_project_snapshot() -> dict[str, object]:
    final_root = locate_final_vision()
    results_dir = find_results_dir(final_root)
    dataset_dir = final_root / "marine-debris-yolo"
    data_yaml = dataset_dir / "data.yaml"
    class_names = read_class_names(data_yaml)
    results_csv = results_dir / "results.csv"

    results = pd.read_csv(results_csv)
    results.columns = [column.strip() for column in results.columns]

    class_rows = [
        (
            class_name,
            CLASS_TRANSLATIONS.get(class_name, class_name.title()),
            CLASS_COLORS[index % len(CLASS_COLORS)],
        )
        for index, class_name in enumerate(class_names)
    ]

    args_file = find_args_file(final_root, results_dir)
    train_args = read_simple_yaml(args_file) if args_file else {}
    predictions = prediction_images(final_root)

    weights = first_existing(
        [
            results_dir / "weights" / "best.pt",
            final_root / "runs" / "detect" / "marine_debris_test" / "weights" / "best.pt",
            final_root / "runs" / "detect" / "marine_debris_test" / "weights" / "last.pt",
        ]
    )

    hero = first_existing(
        ([predictions[0]] if predictions else [])
        + [
            results_dir / "val_batch0_pred.jpg",
            results_dir / "results.png",
            APP_ROOT / "assets" / "hero.png",
        ]
    )

    artifacts = {
        "hero": hero,
        "results_plot": first_existing([results_dir / "results.png"]),
        "labels_plot": first_existing([results_dir / "labels.jpg"]),
        "confusion_matrix": first_existing([results_dir / "confusion_matrix.png"]),
        "confusion_matrix_normalized": first_existing([results_dir / "confusion_matrix_normalized.png"]),
        "pr_curve": first_existing([results_dir / "BoxPR_curve.png"]),
        "f1_curve": first_existing([results_dir / "BoxF1_curve.png"]),
        "precision_curve": first_existing([results_dir / "BoxP_curve.png"]),
        "recall_curve": first_existing([results_dir / "BoxR_curve.png"]),
        "train_batches": [path.resolve() for path in glob_images(results_dir, "train_batch*.*")],
        "validation_pairs": validation_pairs(results_dir, final_root),
        "predictions": predictions,
    }

    return {
        "root": final_root,
        "results_dir": results_dir,
        "results_csv": results_csv.resolve(),
        "dataset_dir": dataset_dir.resolve(),
        "data_yaml": data_yaml.resolve(),
        "classes": class_rows,
        "class_names": class_names,
        "dataset": build_dataset_stats(dataset_dir, class_names),
        "results": results,
        "args": train_args,
        "args_file": args_file,
        "weights": weights,
        "weights_size_mb": round(weights.stat().st_size / (1024 * 1024), 2) if weights and weights.exists() else None,
        "artifacts": artifacts,
        "prediction_count": len(predictions),
        "results_mtime": results_csv.stat().st_mtime,
    }
