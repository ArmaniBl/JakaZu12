import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

hardware = Path(os.environ["JAKA_REG_HARDWARE_SCRIPT"])
sys.path.insert(0, str(hardware.parent))
from windows_hardware import Cameras, displays
from structured_capture import patterns
from dense_reconstruct import decode, centroids
from scanner_atomic import replace_when_available

out = Path(os.environ["JAKA_REG_CAPTURE"])
out.mkdir(parents=True, exist_ok=False)
display = next(item for item in displays() if item["id"] == 3 and not item["main"])
scan = {"address": out.parent.name, "status": "capturing", "display": display,
        "exposure_us": 100000., "gain": 12., "patterns": [], "device_ids": {}}
with tempfile.TemporaryDirectory(prefix="scanner-registration-patterns-") as tmp:
    sequence = Path(tmp)
    for index, (image, metadata) in enumerate(patterns(display["pixels_w"], display["pixels_h"])):
        cv2.imencode(".png", image)[1].tofile(sequence / f"{index:03}.png")
        scan["patterns"].append(dict(index=index, **metadata))

    cameras = Cameras(scan["exposure_us"])
    projector = None
    try:
        for index, (camera, info) in enumerate(cameras.cameras):
            cameras.change(camera.remote_device.node_map, "Gain", scan["gain"])
            scan["device_ids"][str(index)] = info.serial_number
        with (out / "projector.log").open("w") as log:
            projector = subprocess.Popen(
                [sys.executable, str(hardware), "pattern-player", str(sequence), str(display["id"])],
                stdout=log, stderr=subprocess.STDOUT,
            )
            for index in range(len(scan["patterns"])):
                command = sequence / "next"
                command.write_text(str(index))
                replace_when_available(command, sequence / "command")
                deadline = time.monotonic() + 7
                ready = sequence / "ready"
                while not ready.exists() or ready.read_text().strip() != str(index):
                    if projector.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("Projector acknowledgement timed out")
                    time.sleep(.04)
                time.sleep(.25)
                cameras.start()
                try:
                    for _ in range(2):
                        for camera_index in (0, 1):
                            cameras.frame(camera_index)
                    for camera_index in (0, 1):
                        raw, metadata = cameras.frame(camera_index)
                        bayer = np.frombuffer(raw, np.uint8).reshape((metadata["height"], metadata["width"]))
                        gray = cv2.cvtColor(bayer, cv2.COLOR_BayerRG2GRAY)
                        cv2.imencode(".png", gray)[1].tofile(out / f"camera-{camera_index}-{index:03}.png")
                finally:
                    cameras.stop()
                if index % 5 == 0 or index + 1 == len(scan["patterns"]):
                    print(f"{index + 1}/{len(scan['patterns'])} patterns", flush=True)
        scan["status"] = "complete"
    finally:
        try:
            if projector and projector.poll() is None:
                projector.terminate()
                projector.wait(timeout=5)
        finally:
            cameras.close()
            (out / "manifest.json").write_text(json.dumps(scan, indent=2))

decoded = []
for camera_index in (0, 1):
    x, y, valid, _ = decode(out, camera_index, scan)
    decoded.append(centroids(x, y, valid, display["pixels_w"]))
    print(f"Camera {camera_index}: {valid.sum()} decoded pixels", flush=True)
_, left, right = np.intersect1d(decoded[0][0], decoded[1][0], return_indices=True)
np.savez_compressed(out / "stereo-pairs.npz", pixel0=decoded[0][1][left], pixel1=decoded[1][1][right])
print(f"Stereo matches: {len(left)}", flush=True)