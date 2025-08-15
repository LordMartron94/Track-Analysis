import math
from typing import List, Dict, Any

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import cm

from track_analysis.components.track_analysis.wave_scope.model.plot_data import PlotData


class PlotNavigator:
    """
    Interactive navigator for displaying groups of PlotData.
    Use Left/Right arrow keys to navigate pages.
    """
    def __init__(self, pages: List[Dict[str, Any]], main_title: str):
        # Constrained layout automatically avoids overlaps
        self._fig, self._ax = plt.subplots(figsize=(12, 8), constrained_layout=True)
        self._ax.axis("off")

        # Tune padding between/around subplots (works with CL)
        engine = self._fig.get_layout_engine()   # Matplotlib ≥3.6
        if engine is not None:
            engine.set(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.03)


        self._pages = pages
        self._current_page = 0
        self._main_title = main_title

        self._fig.canvas.mpl_connect("key_press_event", self._on_key_press)

    def show(self) -> None:
        if not self._pages:
            return
        self._draw_page()
        plt.show(block=True)

    def _on_key_press(self, event) -> None:
        if event.key == "right":
            self._current_page = (self._current_page + 1) % len(self._pages)
        elif event.key == "left":
            self._current_page = (self._current_page - 1 + len(self._pages)) % len(self._pages)
        else:
            return
        self._draw_page()

    # noinspection t
    def _draw_page(self) -> None:
        self._fig.clf()
        page_info = self._pages[self._current_page]
        plots: List[PlotData] = page_info["plots"]
        n_plots = len(plots)

        # Page-level normalization (shared limits unless per-plot override)
        vmin = float(np.nanmin([np.nanmin(p.data) if p.vmin is None else p.vmin for p in plots]))
        vmax = float(np.nanmax([np.nanmax(p.data) if p.vmax is None else p.vmax for p in plots]))

        n_cols = int(math.ceil(math.sqrt(n_plots)))
        n_rows = int(math.ceil(n_plots / n_cols))
        grid = self._fig.add_gridspec(n_rows, n_cols)

        images = []
        axes = []
        for i, plot in enumerate(plots):
            ax = self._fig.add_subplot(grid[i])
            axes.append(ax)

            # Copy cmap so per-axes set_bad doesn't mutate global cmap
            cmap = cm.get_cmap(plot.cmap).copy()
            if plot.mask_nan_transparent:
                cmap.set_bad(alpha=0.0)
                data = np.ma.masked_invalid(plot.data)
            else:
                data = plot.data

            img = ax.imshow(
                data,
                aspect="auto",
                origin="lower",
                cmap=cmap,
                vmin=plot.vmin if plot.vmin is not None else vmin,
                vmax=plot.vmax if plot.vmax is not None else vmax,
                extent=plot.extent,
                interpolation=plot.interpolation,
            )
            images.append(img)

            ax.set_title(plot.title, pad=6)        # a bit of title padding helps
            ax.set_xlabel(plot.xlabel, labelpad=4) # small label padding
            ax.set_ylabel(plot.ylabel, labelpad=4)

            # Colorbar with a small pad so it doesn't collide with titles
            cbar = self._fig.colorbar(img, ax=ax, pad=0.02)
            cbar.set_label(plot.colorbar_label)

        # Place the suptitle LAST so constrained_layout accounts for it
        page_title = page_info["title"]
        full_title = f"{self._main_title}: {page_title}"
        st = self._fig.suptitle(full_title, fontsize=16)
        st.set_in_layout(True)  # include in CL calculations

        self._fig.canvas.draw_idle()
