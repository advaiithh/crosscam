"""Person Re-ID embedding extractor.

Primary: BoxMOT's OSNet (osnet_x0_25_msmt17) - a model trained specifically to recognise the
same person across cameras. Fallback: torchvision ResNet18 (ImageNet) so the project still runs
if BoxMOT cannot be installed. Both produce 512-d L2-normalised vectors.
"""
import importlib
from pathlib import Path

import numpy as np

import config


class ReIDExtractor:
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.name = None
        self._fn = None
        if config.REID_BACKEND in ("auto", "osnet"):
            try:
                self._init_boxmot()
            except Exception as exc:  # noqa: BLE001 - any failure -> fallback
                print(f"[reid] BoxMOT OSNet unavailable ({exc}); falling back to ResNet18.")
        if self._fn is None:
            self._init_torchvision()
        print(f"[reid] using {self.name}")

    @property
    def app_threshold(self):
        return config.APP_THRESHOLDS.get(self.name, config.DEFAULT_APP_THRESHOLD)

    # ------------------------------------------------------------------ backends
    def _init_boxmot(self):
        rab_cls = None
        # BoxMOT moved this class between releases; try the known locations.
        for mod, cls in (("boxmot.reid.core.auto_backend", "ReidAutoBackend"),
                         ("boxmot.appearance.reid.auto_backend", "ReidAutoBackend"),
                         ("boxmot.appearance.reid_auto_backend", "ReidAutoBackend"),
                         ("boxmot.reid.auto_backend", "ReidAutoBackend"),
                         ("boxmot.reid.core.runtime", "ReID")):  # BoxMOT >= 26
            try:
                rab_cls = getattr(importlib.import_module(mod), cls)
                break
            except (ImportError, AttributeError):
                continue
        if rab_cls is None:
            raise ImportError("ReidAutoBackend not found (is boxmot installed?)")
        rab = rab_cls(weights=Path(config.REID_WEIGHTS), device=self.device, half=False)
        backend = rab.get_backend() if hasattr(rab, "get_backend") else rab.model

        def fn(img, xyxy):
            return np.asarray(backend.get_features(np.asarray(xyxy, dtype=np.float32), img), dtype=np.float32)

        test = fn(np.zeros((256, 128, 3), dtype=np.uint8), [[0, 0, 128, 256]])
        if test.ndim != 2 or test.shape[1] != config.EMB_DIM:
            raise ValueError(f"unexpected embedding shape {test.shape}")
        self._fn = fn
        self.name = Path(config.REID_WEIGHTS).stem

    def _init_torchvision(self):
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        dev = torch.device(self.device if self.device != "cpu" and torch.cuda.is_available() else "cpu")
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        model.fc = torch.nn.Identity()
        model.eval().to(dev)
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        import cv2

        @torch.no_grad()
        def fn(img, xyxy):
            crops = []
            h, w = img.shape[:2]
            for x1, y1, x2, y2 in np.asarray(xyxy, dtype=int):
                crop = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                if crop.size == 0:
                    crop = np.zeros((256, 128, 3), dtype=np.uint8)
                crop = cv2.cvtColor(cv2.resize(crop, (128, 256)), cv2.COLOR_BGR2RGB)
                crops.append(crop)
            batch = torch.from_numpy(np.stack(crops)).to(dev).permute(0, 3, 1, 2).float() / 255.0
            return model((batch - mean) / std).cpu().numpy().astype(np.float32)

        self._fn = fn
        self.name = "resnet18_imagenet"

    # ------------------------------------------------------------------ API
    def __call__(self, img: np.ndarray, xyxy) -> np.ndarray:
        """img: BGR frame, xyxy: (n, 4) boxes -> (n, 512) L2-normalised float32."""
        if len(xyxy) == 0:
            return np.zeros((0, config.EMB_DIM), dtype=np.float32)
        emb = self._fn(img, xyxy)
        return emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
