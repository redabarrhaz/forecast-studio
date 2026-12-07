from pathlib import Path
from threading import Lock

import numpy as np


class LocalTimesFM:
    def __init__(self, path, device="cpu"):
        path = Path(path)

        if not path.is_dir():
            raise ValueError(f"Checkpoint directory not found: {path}")

        if not (path / "config.json").is_file():
            raise ValueError(
                "Expected a TimesFM 3.0 checkpoint directory containing "
                "config.json and its model weights."
            )

        if not list(path.glob("*.safetensors")):
            raise ValueError(
                "No .safetensors weights found in the checkpoint directory."
            )

        from timesfm3 import ModelConfig, TimesFM3Forecaster

        self.engine = TimesFM3Forecaster(
            ModelConfig(
                checkpoint_path=str(path),
                device=device,
                per_core_batch_size=1,
                local_files_only=True,
                force_download=False,
            )
        )
        self.lock = Lock()

    def predict(self, context, horizon, nonnegative=False):
        values = np.asarray(context, dtype=np.float32)

        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("Model input must be a finite 1D time series.")

        if len(values) > self.engine.global_context:
            raise ValueError(
                "Context exceeds the checkpoint's supported limit. "
                "Reduce the context-window setting."
            )

        with self.lock:
            output = self.engine.predict(
                values,
                horizon=int(horizon),
                return_quantiles=True,
                make_positive=False,
                use_symmetric_averaging=False,
                sort_quantiles=True,
            )

        point = np.asarray(output.forecast, dtype=float).reshape(-1)
        quantiles = np.asarray(output.quantiles, dtype=float)

        if point.shape != (horizon,) or quantiles.shape != (horizon, 9):
            raise RuntimeError(
                f"Unexpected model output: {point.shape}, {quantiles.shape}"
            )

        if not np.isfinite(point).all() or not np.isfinite(quantiles).all():
            raise RuntimeError("The model returned nonfinite predictions.")

        # Documented, user-selected postprocessing; not integer rounding.
        if nonnegative:
            point = np.maximum(point, 0)
            quantiles = np.maximum(quantiles, 0)

        return point, quantiles[:, 0], quantiles[:, -1]