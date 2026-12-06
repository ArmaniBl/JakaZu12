import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append("src/ur10_isaac_moveit_config/scripts")
from table_stereo_preview import TableStereoPreview

sample = Path(sys.argv[1])
address = sample.parent.name
manifest = json.loads((sample / "manifest.json").read_text())
if manifest["status"] != "complete":
    raise ValueError(f"{address}: incomplete capture")

motion = []
fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
for camera in (0, 1):
    if len(list(sample.glob(f"camera-{camera}-*.png"))) != 41:
        raise ValueError(f"{address}: camera {camera} missed frames")
    white, black, last = [
        np.asarray(Image.open(sample / f"camera-{camera}-{index:03}.png"), dtype=np.float32)
        for index in (0, 1, 40)
    ]
    shift, response = cv2.phaseCorrelate(white, last)
    if not np.isfinite(shift).all() or response < .2 or np.linalg.norm(shift) > 1.5:
        raise ValueError(f"{address}: unstable camera {camera}, {shift}, {response}")
    motion.append(dict(camera=camera, shift_px=shift, response=response))
    image_ax, contrast_ax = axes[camera]
    image_ax.imshow(white, cmap="gray", vmin=0, vmax=np.percentile(white, 98))
    image_ax.set_title(f"Camera {camera}: white")
    contrast_ax.imshow(np.clip(white - black, 0, 45), cmap="inferno", vmin=0, vmax=45)
    contrast_ax.set_title(f"Camera {camera}: white minus black")
    for ax in axes[camera]:
        ax.set_axis_off()
fig.suptitle(f"{address} | camera coverage")
fig.savefig(sample / "camera-coverage.png", dpi=100)
plt.close(fig)

with np.load(sample / "stereo-pairs.npz", allow_pickle=False) as archive:
    pairs = [archive["pixel0"], archive["pixel1"]]
preview = TableStereoPreview(Path("scans/table-stereo-preview.json"))
if manifest["device_ids"] != preview.devices:
    raise ValueError("Camera identities differ from the stereo model")
points = preview.triangulate(pairs)
np.savez_compressed(sample / "preview-cloud-unregistered.npz", points_m=points)

fig = plt.figure(figsize=(11, 6), layout="constrained")
ax = fig.add_subplot(121, projection="3d")
plan = fig.add_subplot(122)
x, y, z = (points * 1000).T
vmin, vmax = np.percentile(z, [2, 98])
markers = ax.scatter(x, y, z, c=z, s=2, cmap="viridis", vmin=vmin, vmax=vmax)
ax.set(xlabel="X, mm", ylabel="Y, mm", zlabel="Z, mm")
plan.scatter(x, y, c=z, s=2, cmap="viridis", vmin=vmin, vmax=vmax)
plan.set(xlabel="X, mm", ylabel="Y, mm", aspect="equal", title="XY projection")
plan.grid(alpha=.25)
fig.colorbar(markers, ax=[ax, plan], shrink=.72, label="Z, mm")
fig.suptitle(f"{address} | unregistered cloud | {len(points):,} points")
fig.savefig(sample / "preview-cloud-unregistered.png", dpi=180)
report = dict(address=address, stereo_pairs=len(pairs[0]), preview_points=len(points),
              registration="pending", preview_model_signature=preview.signature,
              preview_basis="previous stereo model", motion=motion,
              bounds_p02_p98_m=np.percentile(points, [2, 98], axis=0).tolist())
(sample / "capture-quality.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))