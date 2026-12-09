"""Prepare the three DTU views for official posed MAtCha, retaining metric coordinates."""
import argparse
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np

from e1.io import read_json, sha, write_json
from e1.prepare import _calibration, _read, _roi


VIEWS = (22, 25, 28)


def prepare(source, destination):
    source = Path(source)
    destination = Path(destination)
    paths = [source / "cameras.npz", *(source / "image" / f"{view:06d}.png" for view in VIEWS)]
    inputs = {p.relative_to(source).as_posix(): sha(p) for p in paths}
    if destination.exists():
        note = read_json(destination / "input.json")
        if note["inputs"] != inputs or note["outputs"] != {
            p: sha(destination / p) for p in note["outputs"]
        }:
            raise ValueError("Prepared MAtCha input differs from the current source or manifest")
        return note

    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(prefix=destination.name + ".partial-", dir=destination.parent))
    (stage / "images").mkdir()
    fields, rows = {}, []
    with np.load(paths[0], allow_pickle=False) as cameras:
        for index, (view, path) in enumerate(zip(VIEWS, paths[1:])):
            rgb = _read(path, 3)
            if rgb.shape != (1200, 1600, 3):
                raise ValueError(f"Unexpected image resolution for view {view}")
            spec = dict(camera_id=view, size=[1600, 1200])
            k, pose, _, _ = _calibration(spec, cameras)
            roi, transform = _roi(spec, rgb.shape)
            x, y, side = roi
            pose[:3, 3] *= 0.001
            k_square = k.copy()
            k_square[:2, 2] -= [x, y]
            projection = np.eye(4)
            projection[:3] = k_square @ pose[:3]
            # Upstream indexes cameras by sorted file position and multiplies by scale_mat.
            fields[f"world_mat_{index}"] = projection
            fields[f"scale_mat_{index}"] = np.eye(4)
            target = stage / "images" / path.name
            ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb[y:y+side, x:x+side], cv2.COLOR_RGB2BGR))
            if not ok:
                raise ValueError(f"Cannot encode view {view}")
            encoded.tofile(target)
            rows.append(dict(view=view, filename=path.name, K_depth=transform @ k, K_input=k_square,
                             world_to_camera_m=pose, crop=roi))
    np.savez(stage / "cameras.npz", **fields)
    outputs = {p.relative_to(stage).as_posix(): sha(p) for p in [stage / "cameras.npz", *sorted((stage / "images").glob("*.png"))]}
    note = dict(views=rows, inputs=inputs, outputs=outputs, coordinate_unit="metres", camera_convention="opencv")
    write_json(stage / "input.json", note)
    stage.rename(destination)
    return note


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    note = prepare(args.source, args.out)
    print("Prepared views", [v["view"] for v in note["views"]], args.out, flush=True)


if __name__ == "__main__":
    main()
