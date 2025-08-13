from dataclasses import dataclass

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
