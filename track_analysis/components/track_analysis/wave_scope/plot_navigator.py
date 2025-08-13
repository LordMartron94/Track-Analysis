import math

from matplotlib import pyplot as plt


class PlotNavigator:
    """
    An internal, interactive navigator for displaying groups of plots.
    Use the left and right arrow keys to navigate between pages.
    """
    def __init__(self, pages: list, main_title: str):
        plt.ion()  # Turn on interactive mode
        self.fig, self.ax = plt.subplots(figsize=(12, 8))
        self.ax.axis('off')

        self.pages = pages
        self.current_page = 0
        self.main_title = main_title

        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)

    def show(self):
        if not self.pages:
            return
        self._draw_page()
        plt.show(block=True)

    def _on_key_press(self, event):
        if event.key == 'right':
            self.current_page = (self.current_page + 1) % len(self.pages)
        elif event.key == 'left':
            self.current_page = (self.current_page - 1 + len(self.pages)) % len(self.pages)
        else:
            return
        self._draw_page()

    def _draw_page(self):
        self.fig.clf()
        page_info = self.pages[self.current_page]
        plots = page_info['plots']
        n_plots = len(plots)

        page_title = page_info['title']
        full_title = f"{self.main_title}: {page_title}"
        self.fig.suptitle(full_title, fontsize=16)

        n_cols = int(math.ceil(math.sqrt(n_plots)))
        n_rows = int(math.ceil(n_plots / n_cols))
        grid = self.fig.add_gridspec(n_rows, n_cols)

        for i, plot in enumerate(plots):
            ax = self.fig.add_subplot(grid[i])
            img = ax.imshow(plot.data, aspect='auto', origin='lower', cmap=plot.cmap)
            ax.set_title(plot.title)
            ax.set_xlabel(plot.xlabel); ax.set_ylabel(plot.ylabel)
            cbar = self.fig.colorbar(img, ax=ax); cbar.set_label(plot.colorbar_label)

        self.fig.canvas.draw()
