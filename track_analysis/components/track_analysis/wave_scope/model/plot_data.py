from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class PlotData:
    """A container for all data and metadata needed for a single plot."""
    data: np.ndarray
    title: str
    xlabel: str
    ylabel: str
    colorbar_label: str
    cmap: str

    # Optional rendering hints (all safe defaults)
    vmin: Optional[float] = None
    vmax: Optional[float] = None
    extent: Optional[Tuple[float, float, float, float]] = None  # (xmin, xmax, ymin, ymax)
    interpolation: str = "nearest"
    mask_nan_transparent: bool = True
