"""Create a tiny VOC-structured dataset for smoke tests and CI.

The real PASCAL VOC download is ~900 MB and needs the network; the integration
test and the ``make smoke`` target need neither.  This writes a handful of small
images with coloured rectangles, matching VOC annotations (1-based inclusive, as
the real ones are) and the official directory layout, so every downstream stage
runs against exactly the same interfaces as the real dataset.

**This is not PASCAL VOC.** Nothing produced from it is a result.

Usage
-----
    python scripts/make_synthetic_voc.py --root data/raw/SyntheticVOC/VOC2007 --images 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

__all__ = ["make_synthetic_voc"]

_ANNOTATION_TEMPLATE = """<annotation>
  <folder>VOC2007</folder>
  <filename>{filename}</filename>
  <size><width>{width}</width><height>{height}</height><depth>3</depth></size>
  <segmented>0</segmented>
{objects}</annotation>
"""

_OBJECT_TEMPLATE = """  <object>
    <name>{name}</name>
    <pose>Unspecified</pose>
    <truncated>0</truncated>
    <difficult>{difficult}</difficult>
    <bndbox>
      <xmin>{xmin}</xmin>
      <ymin>{ymin}</ymin>
      <xmax>{xmax}</xmax>
      <ymax>{ymax}</ymax>
    </bndbox>
  </object>
"""


def make_synthetic_voc(
    root: str | Path,
    num_images: int = 8,
    *,
    width: int = 128,
    height: int = 96,
    seed: int = 0,
    classes: tuple[str, ...] = ("aeroplane", "person"),
) -> Path:
    """Write a synthetic VOC2007-style dataset and return its root.

    Each image gets one or two solid rectangles on a textured background; the
    rectangles are the annotated objects, so proposals genuinely can (and do)
    overlap them and the pipeline exercises real matching logic.

    Returns
    -------
    pathlib.Path
        The dataset root (containing ``Annotations``, ``JPEGImages``,
        ``ImageSets/Main``).
    """
    from PIL import Image

    voc_root = Path(root)
    (voc_root / "Annotations").mkdir(parents=True, exist_ok=True)
    (voc_root / "JPEGImages").mkdir(parents=True, exist_ok=True)
    (voc_root / "ImageSets" / "Main").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    image_ids: list[str] = []

    for index in range(num_images):
        image_id = f"{index:06d}"
        image_ids.append(image_id)
        # Textured background so segmentation finds more than one region.
        image = (rng.integers(90, 150, size=(height, width, 3))).astype(np.uint8)

        objects = []
        for object_index in range((index % 2) + 1):
            class_name = classes[(index + object_index) % len(classes)]
            box_width = int(rng.integers(24, 44))
            box_height = int(rng.integers(24, 40))
            x1 = int(rng.integers(4, max(width - box_width - 4, 5)))
            y1 = int(rng.integers(4, max(height - box_height - 4, 5)))
            x2, y2 = x1 + box_width, y1 + box_height
            colour = np.array(
                [(230, 60, 60), (60, 210, 90)][(index + object_index) % 2], dtype=np.uint8
            )
            image[y1:y2, x1:x2] = colour
            objects.append(
                _OBJECT_TEMPLATE.format(
                    name=class_name,
                    difficult=1 if (index == num_images - 1 and object_index == 0) else 0,
                    # VOC coordinates are 1-based inclusive.
                    xmin=x1 + 1,
                    ymin=y1 + 1,
                    xmax=x2,
                    ymax=y2,
                )
            )

        Image.fromarray(image).save(voc_root / "JPEGImages" / f"{image_id}.jpg", quality=95)
        (voc_root / "Annotations" / f"{image_id}.xml").write_text(
            _ANNOTATION_TEMPLATE.format(
                filename=f"{image_id}.jpg",
                width=width,
                height=height,
                objects="".join(objects),
            ),
            encoding="utf-8",
        )

    half = max(len(image_ids) // 2, 1)
    for split, ids in (
        ("train", image_ids[:half]),
        ("val", image_ids[half:]),
        ("trainval", image_ids),
        ("test", image_ids),
    ):
        (voc_root / "ImageSets" / "Main" / f"{split}.txt").write_text(
            "\n".join(ids) + "\n", encoding="utf-8"
        )
    return voc_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/SyntheticVOC/VOC2007"))
    parser.add_argument("--images", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    root = make_synthetic_voc(args.root, args.images, seed=args.seed)
    print(f"synthetic VOC written to {root} ({args.images} images)")
    print("NOTE: this is NOT PASCAL VOC; it exists only to exercise the pipeline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
