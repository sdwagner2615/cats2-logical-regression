#!/usr/bin/env python3

"""
Generate DINOv2 embeddings from a directory tree.

Input:

dataset/
    CatA/
        img1.png
        img2.jpg
    CatB/
        ...

Output:

embeddings.npz
    embeddings  (N,768)
    labels       (N,)
    paths        (N,)
    class_names  (unique labels)
"""

from pathlib import Path
import argparse

import numpy as np
import torch
import timm

from PIL import Image, ImageEnhance
from torchvision import transforms
from tqdm import tqdm


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def build_transform():
    return transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


def load_model(device):
    model = timm.create_model(
        "vit_base_patch14_dinov2",
        pretrained=True,
        num_classes=0,
    )

    model.eval()
    model.to(device)

    return model


def build_augmented_views(image: Image.Image):
    return [
        ("original", image),
        ("flip", image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)),
        ("brightness", ImageEnhance.Brightness(image).enhance(1.1)),
        ("contrast", ImageEnhance.Contrast(image).enhance(1.1)),
    ]


def find_images(root: Path):
    samples = []

    for label_dir in sorted(root.iterdir()):
        if not label_dir.is_dir():
            continue

        label = label_dir.name

        for image in sorted(label_dir.rglob("*")):
            if image.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((label, image))

    return samples


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing one subdirectory per class",
    )

    parser.add_argument(
        "-o",
        "--output",
        default="embeddings.npz",
    )

    parser.add_argument(
        "--augment",
        action="store_true",
        help="Generate augmented views for each image (original, flip, brightness, contrast)",
    )

    args = parser.parse_args()

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Using device: {device}")

    model = load_model(device)
    data_cfg = timm.data.resolve_model_data_config(model)
    #transform = build_transform()
    transform = timm.data.create_transform(**data_cfg, is_training=False)

    samples = find_images(args.input_dir)

    if len(samples) == 0:
        raise RuntimeError("No images found.")

    print(f"Found {len(samples)} images")

    embeddings = []
    labels = []
    paths = []
    augmentation_names = []

    class_names = sorted(
        list(
            {
                label
                for label, _ in samples
            }
        )
    )

    label_to_index = {
        label: i
        for i, label in enumerate(class_names)
    }

    with torch.no_grad():

        for label, image_path in tqdm(samples):

            image = Image.open(image_path).convert("RGB")

            views = build_augmented_views(image)
            if not args.augment:
                views = [("original", image)]

            for augmentation_name, augmented_image in views:
                x = transform(augmented_image).unsqueeze(0).to(device)

                embedding = model(x)

                embedding = embedding.squeeze(0).cpu().numpy().astype(np.float32)

                embeddings.append(embedding)
                labels.append(label_to_index[label])
                paths.append(str(image_path))
                augmentation_names.append(augmentation_name)

    np.savez_compressed(
        args.output,
        embeddings=np.asarray(embeddings, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int32),
        paths=np.asarray(paths),
        class_names=np.asarray(class_names),
        augmentation_names=np.asarray(augmentation_names),
    )

    print()
    print(f"Saved {len(embeddings)} embeddings")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
