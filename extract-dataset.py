#!/usr/bin/env python3
# A script to extract cropped objects from a YOLO dataset for embedding generation.

import argparse
import csv
from pathlib import Path

import yaml
from PIL import Image


PADDING = 0.15


def load_yaml(path: Path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def yolo_to_bbox(xc, yc, w, h, img_w, img_h):
    xmin = (xc - w / 2) * img_w
    ymin = (yc - h / 2) * img_h
    xmax = (xc + w / 2) * img_w
    ymax = (yc + h / 2) * img_h
    return xmin, ymin, xmax, ymax


def pad_bbox(xmin, ymin, xmax, ymax, img_w, img_h, padding=PADDING):
    width = xmax - xmin
    height = ymax - ymin

    xmin -= width * padding
    ymin -= height * padding
    xmax += width * padding
    ymax += height * padding

    xmin = max(0, int(round(xmin)))
    ymin = max(0, int(round(ymin)))
    xmax = min(img_w, int(round(xmax)))
    ymax = min(img_h, int(round(ymax)))

    return xmin, ymin, xmax, ymax


def label_path_from_image(image_path: Path):
    """
    Convert:

        dataset/images/foo/bar.jpg

    into

        dataset/labels/foo/bar.txt
    """

    parts = list(image_path.parts)

    try:
        idx = parts.index("images")
    except ValueError:
        return None

    parts[idx] = "labels"

    return Path(*parts).with_suffix(".txt")


def main():
    parser = argparse.ArgumentParser(
        description="Extract cropped objects from a YOLO dataset for embedding generation."
    )

    parser.add_argument(
        "dataset",
        help="Directory containing data.yaml",
    )

    parser.add_argument(
        "--output",
        default="training-data",
        help="Output directory",
    )

    args = parser.parse_args()

    dataset_root = Path(args.dataset).resolve()

    yaml_file = dataset_root / "data.yaml"

    if not yaml_file.exists():
        raise FileNotFoundError(f"Could not find {yaml_file}")

    cfg = load_yaml(yaml_file)

    train_lists = cfg["train"]
    if isinstance(train_lists, str):
        train_lists = [train_lists]

    class_names = cfg["names"]

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    for cls in class_names:
        (output_root / cls).mkdir(parents=True, exist_ok=True)

    log_rows = []

    total_images = 0
    total_crops = 0

    for train_list in train_lists:

        train_list = Path(train_list)

        list_file = dataset_root / train_list

        if not list_file.exists():
            print(f"WARNING: Missing {list_file}")
            continue

        dataset_name = train_list.parent.name

        print(f"\nProcessing {dataset_name}")

        with open(list_file) as f:
            image_list = [
                line.strip()
                for line in f
                if line.strip()
            ]

        print(f"  {len(image_list)} images")

        for image_rel in image_list:

            image_path = dataset_root / dataset_name / image_rel

            if not image_path.exists():
                print(f"Missing image: {image_path}")
                continue

            label_path = label_path_from_image(image_path)

            if label_path is None or not label_path.exists():
                print(f"Missing label: {image_path.name}")
                continue

            image = Image.open(image_path).convert("RGB")
            img_w, img_h = image.size

            labels_found = []

            with open(label_path) as f:
                annotations = [
                    line.strip()
                    for line in f
                    if line.strip()
                ]

            for ann in annotations:

                cls_id, xc, yc, w, h = map(float, ann.split())

                cls_id = int(cls_id)

                if cls_id >= len(class_names):
                    print(
                        f"Invalid class id {cls_id} in {label_path}"
                    )
                    continue

                class_name = class_names[cls_id]
                labels_found.append(class_name)

                xmin, ymin, xmax, ymax = yolo_to_bbox(
                    xc,
                    yc,
                    w,
                    h,
                    img_w,
                    img_h,
                )

                xmin, ymin, xmax, ymax = pad_bbox(
                    xmin,
                    ymin,
                    xmax,
                    ymax,
                    img_w,
                    img_h,
                )

                crop = image.crop((xmin, ymin, xmax, ymax))

                out_dir = output_root / class_name
                out_dir.mkdir(parents=True, exist_ok=True)

                safe_name = f"{dataset_name}-{image_path.stem}.png"
                out_file = out_dir / safe_name
                #out_file = out_dir / f"{image_path.stem}.jpg"

                crop.save(
                    out_file,
                    format="JPEG",
                    quality=95,
                )

                total_crops += 1

            log_rows.append(
                {
                    "dataset": dataset_name,
                    "image": image_path.name,
                    "labels": ";".join(labels_found),
                }
            )

            total_images += 1

    log_file = output_root / "crop_log.csv"

    with open(log_file, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "image",
                "labels",
            ],
        )

        writer.writeheader()
        writer.writerows(log_rows)

    print("\n===================================")
    print("Finished")
    print("===================================")
    print(f"Images processed : {total_images}")
    print(f"Crops extracted  : {total_crops}")
    print(f"Output           : {output_root}")
    print(f"Log              : {log_file}")


if __name__ == "__main__":
    main()
