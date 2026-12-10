from __future__ import annotations
from typing import Any, Callable, Iterable, Mapping, Protocol, Union
from PySide6 import QtWidgets
from PySide6.QtGui import QBrush, QPen, QTextBlockFormat, QTextCursor, QColor
import pyqtgraph as pg
from pyqtgraph.functions import arrayToQPath
import numpy as np
import shiboken6
from numpy import typing as npt
from PySide6.QtCore import QPointF, Qt, QRectF, Signal, QObject
from PySide6.QtWidgets import QApplication, QMessageBox, QMainWindow
from itertools import repeat

from pyimgroutines.plots._binarycolormap import makeBinaryColormap

from ._keybuffer import KeyBufferCoordinates
from ._validlevelsimageitem import _ValidLevelsImageItem
from .plotitemstate import PgPlotItemState, ViewportStateDialog
from .customitems import EllipseItem, HistogramItem, HybridScatterItem, RestrictedScatterItem, NearestScatterPlotItem

ROIScatterItem = Union[
    pg.ScatterPlotItem,
    pg.PlotDataItem,
    HybridScatterItem,
    RestrictedScatterItem,
]

def closeAllFigs():
    QApplication.closeAllWindows()

def forceShow():
    """
    Forces the GUI to show, which can help when .show() doesn't work.
    Usually, .show() should work, even in ipython. Remember to call
    %gui qt in ipython so that the GUI will not block the interpreter.
    """
    app = pg.mkQApp()
    app.exec()

class PgPlotItem(QObject):
    """
    A wrapper around default PlotItem with extra references.
    This is primarily to aid in image-related functionality.

    This is a subclass of QObject in order to enable signal/slot connections.
    """
    trackingDtype = np.float64

    # Constants used for cursor tracking modes
    CURSOR_SHOW_NONE = 0
    CURSOR_SHOW_POS = 1
    CURSOR_SHOW_VALUE = 2

    # Constants used for target crosshair modes
    TARGET_NONE = 0
    TARGET_LIGHT = 1
    TARGET_DARK = 2

    # Constants used for measure line modes
    MEASURE_LINE_NONE = 0
    MEASURE_LINE_DARK = 1
    MEASURE_LINE_LIGHT = 2

    MEASURE_LINE_STATE_EMPTY = 0 # initial state
    MEASURE_LINE_STATE_POINT = 1 # has placed first point

    # Custom signals
    sigROIselectionChangeFinished = Signal(np.ndarray)
    sigROIscatterSelectionChangeFinished = Signal(object)
    sigMaskChanged = Signal(np.ndarray)

    def __init__(self, plotItem: pg.PlotItem, parent: PgFigure):
        super().__init__() # for signal/slot
        self._plotItem = plotItem
        self._parent = parent
        # Extras
        self._cursorMode = self.CURSOR_SHOW_POS
        self._cursorValueFormatter: Callable[[int, int, Any], str] | None = None
        self._im = None
        # NOTE: where the cursor actually is, not necessarily where the label is
        self._cursorPos = np.array([np.nan, np.nan], dtype=self.trackingDtype)
        self._btmLeftPos = np.array([np.nan, np.nan], dtype=self.trackingDtype)
        self._pixelSize = np.array([np.nan, np.nan], dtype=self.trackingDtype)

        self._mouseLabel = pg.TextItem(text="", anchor=(0, 1))
        self._toggleTextColour() # Just run it so that we get our background colour
        self.addItem(self._mouseLabel, ignoreBounds=True) # On at the start
        # Set custom slot for mouseMoved/mouseClicked
        self._parent.scene().sigMouseMoved.connect(self._parent.mouseMoved) # pyright: ignore
        self._parent.scene().sigMouseClicked.connect(self._parent.mouseClicked) # pyright: ignore

        self._imgData = np.empty((0, 0), dtype=np.float32)
        self._cbar = pg.ColorBarItem()
        self._lockedPointing = False
        self._addHalfPixelBorder = False
        # Custom scatter items
        self._hybridScatters = []
        self._restrictedScatters = []
        self._nearestscatters: list[NearestScatterPlotItem] = []
        # Viewbox jumping
        self._viewBoxFunction = None
        self._viewBoxIndex = -1
        self._viewBoxCount = None
        # Annotations
        self._annotations = dict()
        # Threshold regions
        self._rangedLinearRegions = list()
        self._rangedLinearRegionColourCount = 0

        self._roi = pg.ROI((0, 0),
                           movable=True,
                           rotatable=False,
                           resizable=True,
                           pen=pg.mkPen('k'),
                           hoverPen=pg.mkPen((150,150,150))) # created but not added
        self._roi.addScaleHandle((1, 0),(0, 1))
        self._roi.addScaleHandle((0, 0),(1, 1))
        self._roi.addScaleHandle((0, 1),(1, 0))
        self._roi.addScaleHandle((1, 1),(0, 0))
        self._roiLabel = pg.TextItem(
            "ROI",
            color="w",
            anchor=(0, 1),
            fill=pg.mkBrush(0, 0, 0, 160),
        )
        self._roiLabel.setParentItem(self._roi)
        self._roi.sigRegionChanged.connect(self._positionROILabel)
        self._positionROILabel()
        self._roiChangeFinishedScatters: dict[str, ROIScatterItem] | None = None
        self._roi.sigRegionChangeFinished.connect(self.onROIchangeFinished)

        self._mask = np.zeros((1, 1), dtype=np.uint8)
        self._minimap = pg.ImageItem()

        self._target = pg.TargetItem(movable=False)
        self._targetMode = self.TARGET_NONE

        # TODO: i think using LineSegmentROI might be better here?
        self._measureLine = pg.PlotDataItem(
            [0,1],[0,1],
            pen=pg.mkPen("k", style=Qt.PenStyle.DashLine),
            symbol="o",
            symbolBrush="k",
            symbolPen=None)
        self._measureLineMode = self.MEASURE_LINE_NONE
        self._measureLineState = self.MEASURE_LINE_STATE_EMPTY
        self._measureLineText = pg.TextItem(text="", anchor=(0.5, 0))

        self._amendTitle()

    # Amend existing title label
    def _amendTitle(self):
        # This is primarily to fix the incorrect stretching of columns due to
        # pyqtgraph's internal QGraphicsTextItem implementation of the title

        # First remove the original title item
        self._plotItem.layout.removeItem(self._plotItem.titleLabel) # pyright:ignore
        # Then replace it with a simple QLabel, which respects the layout better
        self._plotItem.titleProxy = QtWidgets.QGraphicsProxyWidget() # pyright:ignore
        self._plotItem.titleLabel = QtWidgets.QLabel('') # pyright:ignore
        self._plotItem.titleLabel.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        titleColor = pg.mkColor('d').name(QColor.NameFormat.HexArgb)
        self._plotItem.titleLabel.setStyleSheet( # pyright:ignore
            f'background: transparent; color: {titleColor};'
        )
        self._plotItem.titleLabel.setAlignment(Qt.AlignmentFlag.AlignCenter) # pyright:ignore
        self._plotItem.titleLabel.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            self._plotItem.titleLabel.sizePolicy().verticalPolicy()
        )
        self._plotItem.titleProxy.setSizePolicy( # pyright:ignore
            QtWidgets.QSizePolicy.Policy.Ignored,
            self._plotItem.titleProxy.sizePolicy().verticalPolicy() # pyright:ignore
        )
        self._plotItem.titleProxy.setWidget(self._plotItem.titleLabel) # pyright:ignore
        # Enforce the outer layout rather than the label's sizing
        self._plotItem.titleLabel.setMinimumSize(0, 0)
        # self._plotItem.titleLabel.setPreferredSize(0, 0)
        self._plotItem.titleProxy.setMinimumSize(0, 0) # pyright:ignore
        self._plotItem.titleProxy.setPreferredSize(0, 0) # pyright:ignore
        self.layout.addItem(self._plotItem.titleProxy, 0, 1) # pyright:ignore

    # Forward everything unknown to the original PlotItem
    def __getattr__(self, name):
        return getattr(self._plotItem, name)

    def scatterPlot(self, *args: Any, **kwargs: Any) -> pg.PlotDataItem:
        """Create a scatter plot and add it to this subplot.

        This explicit forwarding method primarily exposes the dynamically
        delegated API to static tooling such as Pyright and language servers.

        Parameters
        ----------
        *args : Any
            Positional arguments forwarded to the underlying pyqtgraph plot.
        **kwargs : Any
            Keyword arguments forwarded to the underlying pyqtgraph scatter plot.
            The ``pen``, ``brush``, and ``size`` aliases are supported.

        Returns
        -------
        pg.PlotDataItem
            The newly created scatter plot item.
        """
        return self._plotItem.scatterPlot(*args, **kwargs)

    def scatter(self, *args: Any, **kwargs: Any) -> NearestScatterPlotItem:
        """
        Create an annotatable scatter and add it to this subplot.

        Unlike `scatterPlot`, this returns the custom scatter item itself (a
        `NearestScatterPlotItem`) rather than a ``PlotDataItem`` wrapper.
        Points of the returned item can be annotated with the ``x`` hotkey;
        the label text comes from ``item.setAnnotationFormatter(...)``.

        In particular, NearestScatterPlotItems offer:

        - Faster nearest neighbour lookups (usually only tangible with >1M points)
        - Annotation formatting as stated above

        Parameters
        ----------
        *args : Any
            Positional arguments forwarded to ``pg.ScatterPlotItem``, typically
            ``(x, y)``.
        **kwargs : Any
            Keyword arguments forwarded to ``pg.ScatterPlotItem`` (``pen``,
            ``brush``, ``size``, ``symbol``, ``name``, ``data``, ...).

        Returns
        -------
        NearestScatterPlotItem
            The newly created scatter item.
        """
        item = NearestScatterPlotItem(*args, **kwargs)
        # Track it so the annotation hotkey can query it
        self._nearestscatters.append(item)
        self.addItem(item)
        return item

    @property
    def base(self) -> pg.PlotItem:
        """
        Return the underlying, original pyqtgraph PlotItem class.
        """
        return self._plotItem

    @property
    def target(self) -> pg.TargetItem:
        return self._target

    @property
    def mask(self) -> np.ndarray:
        return self._mask

    @property
    def roi(self) -> pg.ROI:
        return self._roi

    @property
    def im(self) -> pg.ImageItem | None:
        return self._im

    @property
    def cbar(self) -> pg.ColorBarItem:
        return self._cbar

    @property
    def mouseLabel(self) -> pg.TextItem:
        return self._mouseLabel

    @property
    def imgData(self) -> np.ndarray:
        return self._imgData

    def zoomTo(
        self,
        pos: tuple[tuple[float,float]|float|None, tuple[float,float]|float|None]
    ):
        # TODO: add docstring
        # NOTE: with aspectLocked, this automatically scales to maintain
        # equal aspect ratio, so it may not exactly respect ranges
        # TODO: ideally for both x/y should support
        # None -> use old range exactly
        # A -> centre around A, maintain old span i.e. A +/- span/2
        # A:B -> directly set range using this
        # A: -> set range from A to upper limit of image bbox
        # :B -> set range from lower limit of image bbox to B
        # : -> exactly enclose image bbox for this coordinate

        # Get the current span
        viewRange = self.viewRange()
        finalRanges = list()

        for p, curRange in zip(pos, viewRange):
            # If the type is a tuple, we use it directly
            if isinstance(p, tuple):
                finalRanges.append(p)
            # If type is float, we maintain the current span
            elif isinstance(p, float):
                span = curRange[1] - curRange[0]
                finalRanges.append((p-span/2, p+span/2))
            # If None, don't change current range
            elif p is None:
                finalRanges.append(curRange)

        # print(finalRanges)
        self.setRange(xRange=finalRanges[0],
                      yRange=finalRanges[1],
                      padding=0)

    def setViewBoxFunction(
        self,
        function: Callable[[int], tuple[tuple[float, float], tuple[float, float]] | tuple[tuple[tuple[float, float], tuple[float, float]], int]] | None,
    ):
        """
        Assign a function that supplies a predefined view box by index.

        The function is called as ``function(index)`` when ``n`` or ``N`` is
        pressed. It must return a view box in the form
        ``((xmin, xmax), (ymin, ymax))``. It may instead return
        ``(viewBox, count)`` to provide the total number of view boxes and
        enable wrapping between the first and last view boxes.
        """
        self._viewBoxFunction = function
        self._viewBoxIndex = -1
        self._viewBoxCount = None
        self._parent._onViewBoxChanged(None, None)

    def navigateViewBox(self, step: int):
        """Move to the next or previous view box supplied by the callback."""
        if self._viewBoxFunction is None:
            return

        index = self._viewBoxIndex + step
        if self._viewBoxCount is not None:
            index %= self._viewBoxCount
        elif index < 0:
            return

        result = self._viewBoxFunction(index)
        if (
            isinstance(result, tuple)
            and len(result) == 2
            and isinstance(result[1], int)
        ):
            viewBox, count = result
            if count <= 0:
                return
            self._viewBoxCount = count
        else:
            viewBox = result

        self._viewBoxIndex = index
        self._parent._onViewBoxChanged(index, self._viewBoxCount)
        self.zoomTo(viewBox)

    def navigateViewBoxTo(self, index: int):
        """Jump directly to a zero-based view-box index if it is in range."""
        if (
            self._viewBoxFunction is None
            or index < 0
            or (
                self._viewBoxCount is not None
                and index >= self._viewBoxCount
            )
        ):
            return

        try:
            result = self._viewBoxFunction(index)
        except IndexError:
            return

        if (
            isinstance(result, tuple)
            and len(result) == 2
            and isinstance(result[1], int)
        ):
            viewBox, count = result
            if count <= 0 or index >= count:
                return
            self._viewBoxCount = count
        else:
            viewBox = result

        if viewBox is None:
            return
        self._viewBoxIndex = index
        self._parent._onViewBoxChanged(index, self._viewBoxCount)
        self.zoomTo(viewBox)

    def ellipses(
        self,
        xy_rxry: np.ndarray,
        pen:  QPen | Iterable[QPen] = pg.mkPen("r")
    ) -> EllipseItem:
        """
        Creates an EllipseItem and adds one or more ellipses to it,
        then adds it to the plot.

        If you need to add more ellipses later, you should directly call
        the .addEllipse() or .addCircle() methods on the returned item.

        Parameters
        ----------
        xy_rxry : np.ndarray
            1D (single ellipse) or 2D (one ellipse per row) array.
            Each ellipse is specified by the centre position (x,y)
            followed by the radii (rx, ry).

        pen : QPen | Iterable[QPen]
            The colour of the border(s) of the ellipse(s).
            If a single QPen is specified, it is used for all the ellipses.
            Otherwise, each QPen is used for its matching ellipse.

        Returns
        -------
        item : EllipseItem
            Returned EllipseItem. Can be used directly to add more ellipses,
            since it is already added to the plot.
        """
        if xy_rxry.ndim == 1:
            xy_rxry = xy_rxry.reshape((1, 4)) # single-row 2d array

        if isinstance(pen, QPen):
            pen = repeat(pen)

        # Create new item if not supplied
        item = EllipseItem()
        for i, (ellipse, ellipsePen) in enumerate(zip(xy_rxry, pen)):
            item.addEllipse(
                ellipse, ellipsePen,
                i == len(xy_rxry) - 1 # update on last one
            )
        self.addItem(item)
        return item

    def circles(self, xy_r: np.ndarray, pen: QPen | Iterable[QPen]) -> EllipseItem:
        """
        Creates an EllipseItem and adds one or more circles to it,
        then adds it to the plot.

        If you need to add more ellipses later, you should directly call
        the .addEllipse() or .addCircle() methods on the returned item.

        Parameters
        ----------
        xy_r : np.ndarray
            1D (single circle) or 2D (one circle per row) array.
            Each circle is specified by the centre position (x,y)
            followed by the radius (r).

        pen : QPen | Iterable[QPen]
            The colour of the border(s) of the circle(s).
            If a single QPen is specified, it is used for all the circles.

        Returns
        -------
        item : EllipseItem
            Returned EllipseItem. Can be used directly to add more circles,
            since it is already added to the plot.
        """
        if xy_r.ndim == 1:
            xy_r = xy_r.reshape((1, 3)) # single-row 2d array

        if isinstance(pen, QPen):
            pen = repeat(pen)

        # Create new item if not supplied
        item = EllipseItem()
        for i, (circle, circlePen) in enumerate(zip(xy_r, pen)):
            item.addCircle(
                circle, circlePen,
                i == len(xy_r) - 1 # update on last one
            )
        self.addItem(item)
        return item

    def linesegments(
        self,
        x: np.ndarray,
        y: np.ndarray,
        pen: QPen | str = "r",
        name: str | None = None
    ) -> QtWidgets.QGraphicsPathItem:
        """
        Plot many disjoint line segments efficiently.

        Parameters
        ----------
        x, y : np.ndarray
            Coordinate arrays. Points are connected as pairs
            (0-1, 2-3, ...).

        pen : QPen | str
            Pen or colour string for the segments.

        name : str | None
            Name for the legend.

        Returns
        -------
        item : QGraphicsPathItem
            The added path item.
        """
        pen = pg.mkPen(pen)
        path = arrayToQPath(x, y, connect='pairs')
        item = QtWidgets.QGraphicsPathItem(path)
        item.setPen(pen)
        self.addItem(item)

        if name is not None:
            item.opts = { # pyright:ignore
                "pen": pen,
                "fillLevel": None,
                "fillBrush": None,
                "symbol": None,
            }
            legend = self.legend
            if legend is None:
                legend = self.addLegend()
            legend.addItem(item, name)

        return item

    def rangedLinearRegion(
        self,
        x: np.ndarray,
        y: np.ndarray,
        lowerBound: float | None = None,
        upperBound: float | None = None,
        pen: QPen | str = "r",
        brush: QBrush | str | None = None,
    ) -> list[pg.LinearRegionItem]:
        """
        Add immovable linear region items where y values are within a range.
        This is primarily for line plots, not image plots.

        Creates one or more LinearRegionItem instances covering x ranges where
        the corresponding y values are within the inclusive bounds. Consecutive
        points in range are grouped into a single region.

        Parameters
        ----------
        x : np.ndarray
            X coordinate array.

        y : np.ndarray
            Y coordinate array, same length as x.

        lowerBound : float | None
            Inclusive lower y bound. If None, no lower bound is applied.

        upperBound : float | None
            Inclusive upper y bound. If None, no upper bound is applied.

        pen : QPen | str
            Pen or colour string for the region borders. Defaults to "r" (red).

        brush : QBrush | str | None
            Brush or colour string for the region fill. Defaults to None (no fill).

        Returns
        -------
        items : list[pg.LinearRegionItem]
            List of created LinearRegionItem instances.
        """
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        if lowerBound is not None and upperBound is not None and lowerBound > upperBound:
            raise ValueError("lowerBound must not exceed upperBound")

        if lowerBound is None and upperBound is None:
            raise ValueError("Must specify at least either upper or lower bound!")
        elif lowerBound is None:
            mask = y <= upperBound
        elif upperBound is None:
            mask = y >= lowerBound
        else:
            mask = (lowerBound <= y) & (y <= upperBound)

        if not np.any(mask):
            return []

        # Find consecutive regions where mask is True
        starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
        ends = np.flatnonzero(mask & ~np.r_[mask[1:], False])
        items = []

        for region_start, region_end in zip(starts, ends):
            # Extend each region halfway into the neighbouring intervals.
            start = (
                x[region_start]
                if len(x) == 1
                else (
                    x[region_start] - 0.5 * (x[1] - x[0])
                    if region_start == 0
                    else 0.5 * (x[region_start - 1] + x[region_start])
                )
            )
            end = (
                x[region_end]
                if len(x) == 1
                else (
                    x[region_end] + 0.5 * (x[-1] - x[-2])
                    if region_end == len(x) - 1
                    else 0.5 * (x[region_end] + x[region_end + 1])
                )
            )

            region = pg.LinearRegionItem(
                [start, end],
                orientation='vertical',
                movable=False,
                pen=pg.mkPen(pen),
                brush=pg.mkBrush(brush) if brush is not None else None
            )
            self.addItem(region)
            items.append(region)

        return items


    def rectangle(
        self,
        xy: tuple | list | np.ndarray,
        wh: tuple | list | np.ndarray,
        pen: str = "r"
    ):
        """
        Adds a rectangle via pg.ROI.

        Parameters
        ----------
        xy : tuple | list | np.ndarray
            Bottom-left point.

        wh : tuple | list | np.ndarray
            Width/height.

        pen : str
            Colour of the rectangle border.


        Returns
        -------
        rect : pg.ROI
            Rectangle item.
        """
        # TODO: change to create plain rectangles? maybe more lightweight than ROI

        # RectROI creates a non-removable scaler at the top right,
        # so we don't use it
        rect = pg.ROI(xy, wh, pen=pg.mkPen(pen), # pyright: ignore
                          movable=False,
                          rotatable=False,
                          resizable=False,
                          antialias=False)
        self.addItem(rect)
        return rect

    def image(
        self,
        arr: np.ndarray,
        xywh: list | None = None,
        xMesh_yMesh: tuple[np.ndarray, np.ndarray] | None = None,
        levels: tuple[float, float] | list | None = None,
        addHalfPixelBorder: bool = True,
        zvalue: int = -100,
        cmap: pg.colormap.ColorMap | None = pg.colormap.get("viridis"),
        colorbar: bool = True,
        includeLegend: bool = False,
        addMinimap: bool = False, # TODO: default True when actually ready
        validLevels: tuple[int, int] | None = None,
    ):
        """
        Plots an image from a numpy array.
        Creates a pg.ImageItem and adds it to the plot, with sensible defaults.
        The expected convention is y-axis upwards, as is created by PgFigure.

        Parameters
        ----------
        arr : np.ndarray
            Input data for the image.

        xywh : list | None
            Bottom-left position (x/y) and width/height (w/h) in a list.
            This is the prioritised method to define the bounding rectangle;
            see xMesh_yMesh for the alternative method if this is None.
            If both methods are left None, it is equivalent to setting this to
            (0, 0) and the number of pixels respectively.

        xMesh_yMesh : tuple[np.ndarray, np.ndarray]
            This alternative method of specifying the bounding rectangle is
            a convenient argument when the x and y meshgrids are available.
            This function will automatically calculate the necessary xywh argument
            above.

        levels : tuple[float, float] | list | None
            Sets levels on the ImageItem (see .setLevels()).
            Defaults to None, which will automatically compute min/max value of the image,
            ignoring pixels outside validLevels when specified.

        validLevels : tuple[int, int] | None
            Inclusive range of valid data values. Pixels outside this range are
            transparent and excluded from automatic level detection; unlike
            levels, this does not set the color scale. Useful for integer images
            with reserved invalid values, such as int32's maximum value. If
            all pixels are invalid, explicit levels are required. The original
            integer image data remains unchanged; only the rendered alpha is masked.

        addHalfPixelBorder : bool
            Whether to automatically add half a pixel as a border around the entire image.
            This ensures that pixels are centred on the points, rather than having the pixels
            be vertices.

            Example: a 2x2 matrix will extend from -0.5 to +1.5 pixels instead of 0 to 2.

            Defaults to True.

        zvalue : int
            Priority/height of the image. Lower numbers will paint the image 'behind' other items.

        cmap : pg.colormap.ColorMap | None
            Colormap to use for the image.
            Defaults to viridis. Use None if you want grayscale,
            which is pyqtgraph's default.

        colorbar : bool
            Whether to include a colorbar. Defaults to True.

        includeLegend : bool
            Whether to include a legend. The image item itself is not added to the legend,
            but this is useful so other traditional plot items can be added and show up.
        """
        # TODO: things are not handled well when multiple images are added
        if includeLegend:
            self.addLegend()

        # Detect levels within validLevels
        if validLevels is not None:
            lower, upper = validLevels
            if lower > upper:
                raise ValueError("validLevels lower bound must not exceed upper bound")
            if levels is None:
                validMask = (arr >= lower) & (arr <= upper)
                firstValid = np.argmax(validMask)
                if not validMask.flat[firstValid]:
                    raise ValueError("No valid pixels for automatic levels")
                initial = arr.flat[firstValid]
                levels = (
                    np.min(arr, where=validMask, initial=initial),
                    np.max(arr, where=validMask, initial=initial),
                )
        # Save reference to image data for this subplot
        self._imgData = arr
        if levels is None:
            # Have to manually get min/max again since setting
            # levels to None specifically disables the autoLevels
            levels = (np.nanmin(arr), np.nanmax(arr))
        if validLevels is None:
            self._im = pg.ImageItem(arr, axisOrder='row-major', levels=levels) # default to row-major instead
        else:
            self._im = _ValidLevelsImageItem(arr, validLevels, axisOrder='row-major', levels=levels)

        pixelWidth = 1
        pixelHeight = 1

        # Default to 0,0 bottom left, width and height in pixels
        if xywh is None:
            if xMesh_yMesh is None:
                xywh = [0, 0, arr.shape[1], arr.shape[0]]
            else:
                # Calculate from the meshes
                xMesh, yMesh = xMesh_yMesh
                xUniqueMesh = np.sort(np.unique(xMesh))
                yUniqueMesh = np.sort(np.unique(yMesh))
                pixelWidth = xUniqueMesh[1] - xUniqueMesh[0]
                pixelHeight = yUniqueMesh[1] - yUniqueMesh[0]
                xywh = [
                    np.min(xMesh),
                    np.min(yMesh),
                    np.max(xMesh) - np.min(xMesh) + pixelWidth,
                    np.max(yMesh) - np.min(yMesh) + pixelHeight
                ]

        # Pixel spacing must be derived from xywh even when no half-pixel
        # border is added; the default values of 1 are only valid for the
        # implicit one-unit-per-pixel image bounds.
        pixelWidth = xywh[2] / arr.shape[1]
        pixelHeight = xywh[3] / arr.shape[0]

        # Centres each pixel on the grid coordinates (instead of corners)
        if addHalfPixelBorder:
            xywh[0] -= 0.5 * pixelWidth
            xywh[1] -= 0.5 * pixelHeight
        self._addHalfPixelBorder = addHalfPixelBorder

        # Cache these for mouse-over mechanics
        self._btmLeftPos[0] = xywh[0]
        self._btmLeftPos[1] = xywh[1]
        self._pixelSize[0] = pixelWidth
        self._pixelSize[1] = pixelHeight

        self._im.setRect(QRectF(*xywh))
        self._im.setZValue(zvalue)
        self._im.setAutoDownsample(False)

        # cm2use = pg.colormap.getFromMatplotlib("viridis")
        if cmap is not None:
            self._im.setLookupTable(cmap.getLookupTable()) # pyright: ignore

        if colorbar:
            self._cbar = self.addColorBar(
                self._im,
                colorMap=cmap,
                interactive=False # default false because large images will lag
            )

        self.addItem(self._im)

        # TODO: DEPRECATED: textitem previously set here but now in ctor
        # Slot to show cursor position
        # self._mouseLabel = pg.TextItem(text="", anchor=(0, 1)) # show to top right of cursor
        # self._mouseLabel.setFlag(self._mouseLabel.GraphicsItemFlag.ItemIgnoresTransformations)
        # self.addItem(self._mouseLabel, ignoreBounds=True)
        # # Set custom slot for mouseMoved/mouseClicked
        # self._parent.scene().sigMouseMoved.connect(self._parent.mouseMoved) # pyright: ignore
        # self._parent.scene().sigMouseClicked.connect(self._parent.mouseClicked) # pyright: ignore

        # Disable auto-range, tends to be buggy/annoying/enter loops
        self.disableAutoRange(pg.ViewBox.XYAxes)

        if addMinimap:
            # TODO: need to draw the rect showing current FOV
            targetLength = 64
            targetDsrH = self._imgData.shape[0] // targetLength
            targetDsrW = self._imgData.shape[1] // targetLength
            targetDsrH = 1 if targetDsrH == 0 else targetDsrH
            targetDsrW = 1 if targetDsrW == 0 else targetDsrW
            self._minimap.setImage(
                self._imgData[::targetDsrH, ::targetDsrW],
                axisOrder='row-major'
            )
            self.scene().addItem(self._minimap)
            # Make sure to position it relative to the subplot
            self.repositionMinimap()

    def histogram(self, *args, **kwargs) -> HistogramItem:
        """
        Creates a HistogramItem from data and adds it to the plot.
        All arguments are forwarded to HistogramItem.fromData.

        Returns
        -------
        item : HistogramItem
            The added histogram item.
        """
        item = HistogramItem.fromData(*args, **kwargs)
        self.addItem(item)
        return item

    def hybridscatter(
        self,
        points: np.ndarray,
        tile_size,
        img_dims=(2048, 2048),
        img_xywh=None,
        max_tile_span: int = 3,
        symbol="o",
        brush="w",
        pen=(200, 200, 200),
        name=None,
        coarse_color=None,
        size=10,
        **kwargs
    ) -> HybridScatterItem:
        """
        Add a coarse-image and tile-backed raw-scatter representation.

        The coarse image and raw scatter are both added to this subplot. Range
        changes select between them and populate the raw scatter with points
        from the visible spatial-grid tiles.

        Parameters
        ----------
        points : np.ndarray, shape (N, 2)
            Point coordinates stored as ``(x, y)`` pairs.

        tile_size : float or array-like, shape (2,)
            Width and height of each spatial-grid tile. A scalar creates square
            tiles.

        img_dims : tuple[int, int], default (2048, 2048)
            Coarse image dimensions as ``(height, width)``.

        img_xywh : array-like, shape (4,), optional
            Coarse image bounds as ``(x, y, width, height)``. By default, the
            bounds are derived from `points`.

        max_tile_span : int, default 3
            Maximum loaded tile span along each axis for showing raw points.
            Raw mode requires a view span no larger than one fewer tile along
            each axis, ensuring panning cannot exceed this loading limit.

        symbol : str or QPainterPath, default "o"
            Symbol passed to :class:`pyqtgraph.ScatterPlotItem`.

        brush : color-like or QBrush, default "w"
            Fill color for raw scatter symbols. This also determines the coarse
            image color when `coarse_color` is ``None``.

        pen : color-like, QPen, or None, default (200, 200, 200)
            Outline pen for raw scatter symbols.

        name : str, optional
            Scatter item name, typically used by plot legends.

        coarse_color : color-like, optional
            Endpoint color for the coarse image's black-to-color gradient. When
            ``None``, the color is taken from `brush`.

        size : float, default 10
            Raw scatter symbol size in pixels when ``pxMode=True``. The default
            matches pyqtgraph's ``PlotDataItem`` size used by ``plot()``.

        **kwargs
            Additional arguments forwarded to
            :class:`pyqtgraph.ScatterPlotItem`.

        Returns
        -------
        HybridScatterItem
            Controller containing the added coarse image and raw scatter items.
        """
        if coarse_color is None:
            coarse_color = pg.mkBrush(brush).color()
        item = HybridScatterItem(
            points,
            tile_size,
            img_dims=img_dims,
            img_xywh=img_xywh,
            max_tile_span=max_tile_span,
            symbol=symbol,
            brush=brush,
            pen=pen,
            name=name,
            coarse_color=coarse_color,
            size=size,
            **kwargs
        )
        self._hybridScatters.append(item)
        self.addItem(item.coarseimg)
        self.addItem(item.scatter)
        # Guard against multiple connections; we just lazily connect on first invocation
        if len(self._hybridScatters) == 1:
            self.vb.sigRangeChanged.connect(self._mutateHybridScatters)
        self._mutateHybridScatters()
        return item

    def _mutateHybridScatters(self, *args):
        view_range = self.viewRange()
        # print(f"PgPlotItem._mutateHybridScatters: view_range={view_range}")
        x_range, y_range = view_range
        view_span = np.array([
            x_range[1] - x_range[0],
            y_range[1] - y_range[0],
        ])

        for item in self._hybridScatters:
            # A view wider than M - 1 tiles can overlap more than M tiles as it
            # pans across tile boundaries, so gate raw mode on this invariant span.
            # e.g. 2.5 tiles can actually 'touch' 4 tiles
            # |  T1 |  T2 |  T3 |  T4 |
            #    |    viewport     |
            # Hence the correct limit is actually -1 of this, to ensure that only
            # up to max_tile_span of tiles actually get loaded
            max_raw_view_span = (item.max_tile_span - 1) * item.grid.tile_size
            if np.any(view_span > max_raw_view_span):
                item.showCoarse()
                continue

            # If it fits in the max span then we retrieve the tiles
            tile_indices = item.grid.getTileIndicesOverlappingBox(
                x_range[0], y_range[0], x_range[1], y_range[1]
            )
            if len(tile_indices) == 0:
                item.showCoarse()
                continue

            tile_span = np.ptp(tile_indices, axis=0) + 1
            if np.all(tile_span <= item.max_tile_span):
                item.setRawTiles(tile_indices)
                item.showRaw()
            else:
                item.showCoarse()

    def restrictedscatter(
        self,
        points: np.ndarray,
        tile_size,
        max_tile_span: int = 3,
        symbol="o",
        brush="w",
        pen=None,
        name=None,
        **kwargs
    ) -> RestrictedScatterItem:
        """
        Create and add a scatter that only appears when zoomed in sufficiently.
        At coarser zoom levels the scatter is hidden entirely.
        """
        item = RestrictedScatterItem(
            points,
            tile_size,
            max_tile_span=max_tile_span,
            symbol=symbol,
            brush=brush,
            pen=pen,
            name=name,
            **kwargs
        )
        self._restrictedScatters.append(item)
        self.addItem(item.scatter)
        self.vb.sigRangeChanged.connect(self._mutateRestrictedScatters)
        self._mutateRestrictedScatters()
        return item

    def _mutateRestrictedScatters(self, *args):
        view_range = self.viewRange()
        x_range, y_range = view_range
        for item in self._restrictedScatters:
            tile_indices = item.grid.getTileIndicesOverlappingBox(
                x_range[0], y_range[0], x_range[1], y_range[1]
            )
            if len(tile_indices) == 0:
                item.hideRaw()
                continue
            tile_span = np.ptp(tile_indices, axis=0) + 1
            if np.all(tile_span <= item.max_tile_span):
                item.setRawTiles(tile_indices)
                item.showRaw()
            else:
                item.hideRaw()

    def overlaySegmentsOnImage(
        self,
        segments: np.ndarray,
        color: QColor = pg.mkColor(255,255,255,100)
    ):
        offColor = pg.mkColor(0,0,0,0)
        onColor = pg.mkColor(color)
        # Requires that the image exists
        if self._im is None:
            raise ValueError("Image must be set before overlaying segments")
        # Create overlay with same shape
        overlay = np.zeros(self._imgData.shape, dtype=np.uint8)
        for seg in segments:
            overlay[seg[0], seg[1]:seg[2]+1] = 1 # +1 because end is inclusive
        overlayItem = pg.ImageItem(overlay, axisOrder='row-major') # default to row-major instead

        # Retrieve from original image values
        xywh = [self._btmLeftPos[0],
                self._btmLeftPos[1],
                self._pixelSize[0] * self._imgData.shape[1],
                self._pixelSize[1] * self._imgData.shape[0]]
        overlayItem.setRect(xywh)
        overlayItem.setZValue(-1) # TODO: allow setting in args?
        overlayItem.setAutoDownsample(False)

        overlayItem.setLookupTable(makeBinaryColormap(offColor, onColor).getLookupTable()) # pyright:ignore
        self.addItem(overlayItem)
        # TODO: by itself this doesn't really work too well since it's hard to differentiate
        # against the original image with transparency on

    def setCursorValueFormatter(
        self, formatter: Callable[[int, int, Any], str] | None
    ) -> None:
        """
        Set the text formatter for the V hotkey's pixel-value cursor mode.

        Called as ``formatter(row, col, value)`` for an in-bounds image pixel,
        with the original array value. Return the complete cursor text.
        Passing None restores the default ``[row, col]: value`` text.
        Position and hidden cursor modes are unaffected.
        """
        if formatter is not None and not callable(formatter):
            raise TypeError("formatter must be callable or None")
        self._cursorValueFormatter = formatter
        if self._cursorMode == self.CURSOR_SHOW_VALUE:
            self._setMouseLabelTextAndPos()

    def _rotateCursorMode(self):
        if self._im is None:
            # Plots without images only support position and hidden-label modes.
            self._cursorMode = (
                self.CURSOR_SHOW_NONE
                if self._cursorMode == self.CURSOR_SHOW_POS
                else self.CURSOR_SHOW_POS
            )
        else:
            self._cursorMode = (self._cursorMode + 1) % 3
        self._setMouseLabelTextAndPos()

    def _toggleTextColour(self):
        colour = self._mouseLabel.color
        # Invert the colour
        self._mouseLabel.setColor(
            pg.mkColor(
                255 - colour.red(),
                255 - colour.green(),
                255 - colour.blue(),
            )
        )
        # Invert the background
        cur = QTextCursor(self._mouseLabel.textItem.document())
        cur.select(QTextCursor.SelectionType.BlockUnderCursor)
        bf = QTextBlockFormat()
        bf.setBackground(QColor(colour.red(), colour.green(), colour.blue(), 128))
        cur.mergeBlockFormat(bf)

    def _getNearestImagePointIndex(self, pos: np.ndarray | None = None, enforceInRange: bool = True) -> np.ndarray | None:
        """
        Returns an index pair in [X, Y]. Note the direction is reversed!
        """
        if pos is None:
            pos = self._cursorPos
        # Without an image, _btmLeftPos/_pixelSize are still nan, so there is
        # no pixel grid to index into; bail out before the nan arithmetic
        # below silently passes the range check and casts to garbage ints.
        if self._im is None or self._imgData.size == 0:
            return None
        # NOTE: cursorPos may be nan/invalid if hovering over another subplot
        if np.all(np.isnan(pos)):
            return None
        offset = pos - self._btmLeftPos
        index = offset / self._pixelSize # this is in x/y
        dataRows, dataCols = self._imgData.shape
        if enforceInRange:
            if np.any(index < 0) or index[0] >= dataCols or index[1] >= dataRows: # pyright: ignore
                return None
        return index.astype(np.int32)

    def _getLockedPosition(self, pos: np.ndarray | None = None):
        index = self._getNearestImagePointIndex(pos)
        if index is None:
            return None, None

        # _btmLeftPos is the image rectangle corner in both modes. Pixel
        # indices refer to pixel cells, so the locked position is always at
        # the centre of the selected cell, half a pixel from that corner.
        bottomLeftPointerPos = self._btmLeftPos + self._pixelSize * 0.5
        return index * self._pixelSize + bottomLeftPointerPos, index

    def _getImagePosFromIndex(self, index: tuple[int, int] | np.ndarray):
        return self._btmLeftPos + 0.5 * self._pixelSize * self._addHalfPixelBorder + np.array([index[1] * self._pixelSize[0], index[0] * self._pixelSize[1]])

    def _addAnnotationItem(self, key, x: float, y: float, text: str) -> pg.TextItem:
        """
        Create a fixed-size annotation box at (x, y) and register it under `key`.

        If an annotation is already registered under `key` it is removed
        first, so calling this twice with the same key replaces rather than
        stacks. Toggling (remove if present, otherwise add) is not done here;
        the ``x`` hotkey handler does that using `removeAnnotation`'s return
        value before calling `annotate` / `annotateScatterPoint`.

        Parameters
        ----------
        key : hashable
            Key into ``self._annotations``. Image pixels use ``(row, col)``;
            scatter points use ``(item, index)``.
        x, y : float
            Plot coordinates the box is anchored to.
        text : str
            Label text.

        Returns
        -------
        pg.TextItem
            The added annotation item.
        """
        # White box, black border and text, bottom-left anchored at the point
        annotation = pg.TextItem(
            text=text,
            anchor=(0, 1),
            fill=pg.mkColor(255, 255, 255), # white background
            border=pg.mkPen("k", width=1),
        )
        # Just set text colour
        annotation.setColor(pg.mkColor("k"))
        annotation.setPos(x, y)
        self.addItem(annotation, ignoreBounds=True)
        # Replace any existing annotation under the same key
        if key in self._annotations:
            self.removeAnnotation(key)
        self._annotations[key] = annotation
        return annotation

    def annotate(
        self,
        index: tuple[int, int] | np.ndarray,
    ) -> pg.TextItem:
        """
        Add a fixed-size annotation box for the image pixel corresponding to `index`.

        The annotation is anchored at the centre of the selected pixel and
        contains its X/Y plot location and image value. The box follows the
        image point during panning and zooming without changing screen size.

        Parameters
        ----------
        index : tuple[int, int] | np.ndarray
            (row, col) of the image data that should be annotated.

        Returns
        -------
        pg.TextItem
            The added annotation item.

        Raises
        ------
        ValueError
            If no image is set.
        """
        if self._im is None or self._imgData.size == 0:
            raise ValueError("Image must be set before adding an annotation")

        # x, y = lockedPos
        x, y = self._getImagePosFromIndex(index)
        value = self._imgData[int(index[0]), int(index[1])]
        # Track internally so that explicit annotate() calls are also
        # tracked; previously only the 'x' keyboard shortcut stored them.
        rowcolindex = (int(index[0]), int(index[1]))
        return self._addAnnotationItem(
            rowcolindex, x, y, f"X,Y: ({x:.6g}, {y:.6g})\nValue: {value}"
        )

    def annotateScatterPoint(
        self, item: NearestScatterPlotItem, index: int
    ) -> pg.TextItem:
        """
        Add an annotation box for point `index` of scatter `item`.

        The text is produced by the item's annotation formatter (see
        `NearestScatterPlotItem.setAnnotationFormatter`). The annotation is
        keyed by ``(item, index)`` so it can be toggled or cleared like image
        annotations.

        Parameters
        ----------
        item : NearestScatterPlotItem
            Scatter item, typically created via `scatter`.
        index : int
            Position of the point in the scatter arrays.

        Returns
        -------
        pg.TextItem
            The added annotation item.
        """
        # Anchor at the point itself; text is the user-controlled formatter's
        xs, ys = item.getData()
        return self._addAnnotationItem(
            (item, int(index)), float(xs[index]), float(ys[index]), item.annotationText(index)
        )

    def _nearestScatterPoint(
        self, pos: np.ndarray
    ) -> tuple[NearestScatterPlotItem, int] | None:
        """
        Find the scatter point under `pos` across all `scatter` items.

        Parameters
        ----------
        pos : np.ndarray
            (x, y) query position in plot coordinates.

        Returns
        -------
        (item, index) or None
            The item and point index of the closest hit, or None if no
            point's symbol covers the position.
        """
        if np.any(np.isnan(pos)):
            return None
        # Ask each tracked scatter for its nearest hit and keep the closest
        best = None
        bestDistance = np.inf
        for item in self._nearestscatters:
            hit = item.nearestPoint(float(pos[0]), float(pos[1]))
            if hit is not None and hit[1] < bestDistance:
                best, bestDistance = (item, hit[0]), hit[1]
        return best

    def removeAnnotation(self, index) -> bool:
        """
        Remove the annotation under key `index`, if one exists.

        Parameters
        ----------
        index : hashable
            ``(row, col)`` for an image pixel or ``(item, index)`` for a
            scatter point.

        Returns
        -------
        bool
            True if an annotation was removed.
        """
        item = self._annotations.pop(index, None)
        if item is None:
            return False
        self.removeItem(item)
        item.deleteLater()
        return True

    def clearAnnotations(self):
        """Remove all annotations from this plot."""
        for item in self._annotations.values():
            self.removeItem(item)
            item.deleteLater()
        self._annotations.clear()

    def _replaceMouseLabelText(self, newtext: str):
        # The pyqtgraph one will reset all formatting;
        # we have to use qtextcursor directly
        c = QTextCursor(self._mouseLabel.textItem.document())
        c.select(QTextCursor.SelectionType.Document)
        c.insertText(newtext)

    def _setMouseLabelTextAndPos(self):
        # Set the position of the label
        if self._lockedPointing:
            pos, index = self._getLockedPosition()
        else:
            pos = self._cursorPos
            index = None

        # Only set text if position is valid
        if pos is not None:
            self._mouseLabel.setPos(pos[0], pos[1])

            # Set the text of the label
            if self._cursorMode == self.CURSOR_SHOW_POS:
                self._replaceMouseLabelText(f"{pos[0]:.6g}, {pos[1]:.6g}")
            elif self._cursorMode == self.CURSOR_SHOW_VALUE:
                # Defensive guard for stale value mode if an image is absent or empty.
                if self._im is None or self._imgData.size == 0:
                    self._replaceMouseLabelText("")
                    return

                index = self._getNearestImagePointIndex() # pyright: ignore
                if index is None:
                    self._replaceMouseLabelText(f"OOB") # pyright: ignore
                else:
                    row, col = int(index[1]), int(index[0])
                    value = self._imgData[row, col] # pyright: ignore
                    text = (
                        f"[{row}, {col}]: {value}"
                        if self._cursorValueFormatter is None
                        else self._cursorValueFormatter(row, col, value)
                    )
                    self._replaceMouseLabelText(text)
            else:
                self._replaceMouseLabelText("")
        else:
            self._replaceMouseLabelText("")


    def _setCursorPositionInPlot(self, coords):
        self._cursorPos[0] = coords.x()
        self._cursorPos[1] = coords.y()

    def _toggleImage(self):
        if self._im is not None:
            self._im.setVisible(
                not self._im.isVisible()
            )

    def _toggleLockedPointing(self):
        self._lockedPointing = not self._lockedPointing
        # Re-render the text labels
        self._setMouseLabelTextAndPos()

    def _positionROILabel(self):
        self._roiLabel.setPos(0, self._roi.size().y())

    def _setROIState(
        self,
        visible: bool,
        pos: tuple[float, float] | None = None,
        size: tuple[float, float] | None = None,
    ):
        """Set ROI geometry/visibility and notify selection listeners once."""
        if (pos is None) != (size is None):
            raise ValueError("ROI position and size must be provided together.")
        if pos is not None and size is not None:
            self._roi.setPos(pos, update=False)
            self._roi.setSize(size, update=False)

        isAdded = self._roi in self.base.items
        if visible and not isAdded:
            self.addItem(self._roi)
        elif not visible and isAdded:
            self.removeItem(self._roi)

        if pos is not None:
            # Batch geometry updates, then notify downstream listeners once.
            self._roi.stateChanged(finish=False)
        self.onROIchangeFinished()

    def _toggleROI(self):
        if self._roi in self.base.items:
            self._setROIState(False)
        else:
            viewrangeX, viewrangeY = self.viewRange()
            centre = np.array([
                0.5*(viewrangeX[0]+viewrangeX[1]), 0.5*(viewrangeY[0]+viewrangeY[1])
            ])
            wh = np.array([
                (viewrangeX[1]-viewrangeX[0])/2, (viewrangeY[1]-viewrangeY[0])/2])
            self._setROIState(True, tuple(centre-wh/2), tuple(wh))

    def getROIselectedData(self, roi: pg.ROI | None = None) -> np.ndarray | None:
        """
        Retrieves image data within a specified ROI.

        Parameters
        ----------
        roi : pg.ROI | None
            The ROI used to define the image data retrieval.
            Defaults to None, which uses the current figure's ROI;
            otherwise specify a different custom ROI. This is generally
            used when taking an ROI from a different subplot, for example.

        Returns
        -------
        np.ndarray | None
            Retrieved image data.
        """
        if roi is None:
            roi = self._roi # Default to self ROI

        if self._im is None:
            return None

        roiPos = roi.pos()
        roiSize = roi.size()
        # print(roiPos)
        # print(roiSize)
        # Note that this is X then Y
        startImgIdx = self._getNearestImagePointIndex(np.array(roiPos), enforceInRange = False)
        endImgIdx = self._getNearestImagePointIndex(
            np.array(roiPos + roiSize),
            enforceInRange = False
        ) + 1 # add 1 to include the final # pyright:ignore

        if startImgIdx is None or endImgIdx is None:
            raise ValueError(f"Invalid ROI: {startImgIdx} {endImgIdx}")

        # print(startImgIdx)
        # print(endImgIdx)

        # handle corners outside bounds
        startImgIdx[0] = max(startImgIdx[0], 0)
        startImgIdx[1] = max(startImgIdx[1], 0)
        endImgIdx[0] = min(endImgIdx[0], self._imgData.shape[1]) # NOTE: idx is in X/Y
        endImgIdx[1] = min(endImgIdx[1], self._imgData.shape[0]) # hence reversed against shape
        # print(startImgIdx)
        # print(endImgIdx)

        selection = self._imgData[startImgIdx[1]:endImgIdx[1], startImgIdx[0]:endImgIdx[0]]
        return selection

    def onROIchangeFinished(self):
        # We get the selected data if ROI is on, otherwise None
        if self._roi in self.base.items:
            selection = self.getROIselectedData()
            self.sigROIselectionChangeFinished.emit(selection)
            scatterSelection = None
            if self._roiChangeFinishedScatters is not None:
                scatterSelection = self.getROIselectedScatterData(
                    self._roiChangeFinishedScatters
                )
                self.sigROIscatterSelectionChangeFinished.emit(scatterSelection)
            self.updateROILabel(selection, scatterSelection)

    def updateROILabel(
        self,
        imageSelection: np.ndarray | None,
        scatterSelection: dict[str, np.ndarray] | None,
    ) -> None:
        """
        Set the ROI label using the default scatter-count format.

        IMPORTANT: This is a default implementation; users should override
        this method to customize the label.

        The default intentionally ignores ``imageSelection`` and displays the
        number of selected points for each named scatter as
        ``ROI: <count>(<name>) / ...``.
        """
        counts = (
            []
            if scatterSelection is None
            else [
                f"{points.shape[0]}({name})"
                for name, points in scatterSelection.items()
            ]
        )
        label = f"ROI: {' / '.join(counts)}" if counts else "ROI"
        self._roiLabel.setText(label)

    def configureOnROIchangeFinishedScatters(
        self,
        items: Mapping[str, ROIScatterItem] | None,
    ) -> None:
        """
        Set the scatter items queried when ROI selection changes finish.

        Pass None to disable automatic scatter selection. The items must be
        pyqtgraph ScatterPlotItems or PlotDataItems, or this library's
        HybridScatterItem and RestrictedScatterItem controllers. Mapping keys
        are string labels used to identify each selection in the emitted data.
        """
        if items is None:
            self._roiChangeFinishedScatters = None
            return
        if any(not isinstance(name, str) for name in items):
            raise TypeError("Scatter item names must be strings")
        self._roiChangeFinishedScatters = dict(items)

    def getROIselectedScatterData(
        self,
        items: Mapping[str, ROIScatterItem],
        roi: pg.ROI | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Return the selected coordinates from each scatter item.

        The result maps each string label in ``items`` to an ``(N, 2)`` array
        of ``(x, y)`` coordinates inside the ROI. Hybrid and restricted scatter
        controllers are queried against their full source points, not only
        visible tiles.
        """
        if roi is None:
            roi = self._roi
        if any(not isinstance(name, str) for name in items):
            raise TypeError("Scatter item names must be strings")

        roiPos = roi.pos()
        roiSize = roi.size()
        xMin, yMin = roiPos.x(), roiPos.y()
        xMax, yMax = xMin + roiSize.x(), yMin + roiSize.y()
        selections = {}

        for name, item in items.items():
            if isinstance(item, (HybridScatterItem, RestrictedScatterItem)):
                points = np.asarray(item.grid.point_buffer)
                if points.ndim != 2 or points.shape[1] != 2:
                    raise ValueError("Scatter source points must have shape (N, 2)")
                x, y = points[:, 0], points[:, 1]
            elif isinstance(item, pg.ScatterPlotItem):
                x, y = item.data["x"], item.data["y"]
            elif isinstance(item, pg.PlotDataItem):
                x, y = item.getData()
                if x is None or y is None:
                    x = y = np.empty(0)
            else:
                raise TypeError(
                    "Unsupported scatter item type: "
                    f"{type(item).__name__}"
                )

            x = np.asarray(x)
            y = np.asarray(y)
            if x.shape != y.shape:
                raise ValueError("Scatter x and y coordinates must have matching shapes")
            inside = (
                (x >= xMin) & (x <= xMax)
                & (y >= yMin) & (y <= yMax)
            )
            selections[name] = np.column_stack((x[inside], y[inside]))

        return selections

    def setMaskFromLinearRegionItem(self, item: pg.LinearRegionItem):
        # TODO: maybe make a custom MaskItem
        if self._imgData is None:
            return

        region = item.getRegion()
        self._mask = np.logical_and(
            self._imgData >= region[0],
            self._imgData <= region[1]
        ).astype(np.uint8)
        self.sigMaskChanged.emit(self._mask)

    def linkToLinearRegionItem(self, item: pg.LinearRegionItem):
        # TODO: maybe make a custom MaskItem
        item.sigRegionChangeFinished.connect(self.setMaskFromLinearRegionItem)

    def _toggleMinimap(self):
        if self._minimap in self.scene().items():
            self.scene().removeItem(self._minimap)
        else:
            self.scene().addItem(self._minimap)

    def repositionMinimap(self):
        pltWindowPos = self.base.pos()
        self._minimap.setRect(pltWindowPos.x()+50,pltWindowPos.y()+50,32,-32) # set height negative so it's +ve y upwards

    def _handleTargeting(self):
        if self._lockedPointing:
            lockedPos, _ = self._getLockedPosition()
            if lockedPos is not None:
                self._target.setPos(lockedPos[0], lockedPos[1])
        else:
            self._target.setPos(self._cursorPos) # could also use self._cursorPos?

    def _toggleTargeting(self):
        self._targetMode = (self._targetMode + 1) % 3
        if self._targetMode == self.TARGET_NONE:
            self.removeItem(self._target)
        else:
            if self._target not in self.base.items:
                self.addItem(self._target)
            if self._targetMode == self.TARGET_LIGHT:
                self._target.setPen(pg.mkPen(255,255,0))
            if self._targetMode == self.TARGET_DARK:
                self._target.setPen(pg.mkPen(0,0,255))

    def _toggleMeasureLineMode(self):
        self._measureLineMode = (self._measureLineMode + 1) % 3
        if self._measureLineMode == self.MEASURE_LINE_NONE:
            self._removeMeasureLine()
        elif self._measureLineMode == self.MEASURE_LINE_DARK:
            self._measureLine.setPen("k")
            self._measureLine.setSymbolBrush("k")
            self._measureLineText.setColor(pg.mkColor("k"))
        elif self._measureLineMode == self.MEASURE_LINE_LIGHT:
            self._measureLine.setPen("w")
            self._measureLine.setSymbolBrush("w")
            self._measureLineText.setColor(pg.mkColor("w"))

    def _removeMeasureLine(self):
        if self._measureLine in self.base.items:
            self.removeItem(self._measureLine)
        if self._measureLineText in self.base.items:
            self.removeItem(self._measureLineText)
        self._measureLineState = self.MEASURE_LINE_STATE_EMPTY

    def _updateMeasureLineText(self):
        x, y = self._measureLine.getData()
        if x is None or y is None or len(x) < 2:
            self._measureLineText.setText("")
            return
        dist = np.hypot(x[1] - x[0], y[1] - y[0])
        self._measureLineText.setText(f"{dist:.6g}")
        self._measureLineText.setPos(0.5 * (x[0] + x[1]), 0.5 * (y[0] + y[1]))

        # Define anchor
        # Anchor is defined with 0,0 at the top left (text on bottom right)
        # so y is flipped but x is the same
        theta = np.arctan2(y[1] - y[0], x[1] - x[0]) + np.pi / 2
        self._measureLineText.setAnchor((0.5 * np.cos(theta)+0.5, -0.5 * np.sin(theta)+0.5))

    def _changeMeasureLine(self, pos: QPointF):
        if self._measureLineMode == self.MEASURE_LINE_NONE:
            return

        if self._measureLineState == self.MEASURE_LINE_STATE_EMPTY:
            self._measureLine.setData(
                [pos.x(), pos.x()],
                [pos.y(), pos.y()]
            )
            # Show the measure line
            self.addItem(self._measureLine)
            self.addItem(self._measureLineText, ignoreBounds=True)
            if self._measureLineMode == self.MEASURE_LINE_DARK:
                self._measureLineText.setColor(pg.mkColor("k"))
            elif self._measureLineMode == self.MEASURE_LINE_LIGHT:
                self._measureLineText.setColor(pg.mkColor("w"))
            # Change state
            self._measureLineState = self.MEASURE_LINE_STATE_POINT

        elif self._measureLineState == self.MEASURE_LINE_STATE_POINT:
            # Amend the second point
            x, y = self._measureLine.getData()
            if x is not None and y is not None:
                x[1] = pos.x()
                y[1] = pos.y()
            self._measureLine.setData(x, y)
            self._updateMeasureLineText()

class PgFigure(QMainWindow):
    """
    A pyqtgraph 'figure', built on a QMainWindow containing a GraphicsLayoutWidget,
    and internal PgPlotItems, which are subclasses around pg.PlotItem.

    General use-case is to create this, and then use .setPlotGrid() if multiple subplots are required,
    similar to matplotlib's plt.subplots().

    Each subplot can be accessed via the index operator (or via .plt if there is only 1 subplot).

    Examples:
        fig = PgFigure()
        fig.plt.image(...)

        mfig = PgFigure()
        mfig.setPlotGrid(2, 2) # 2x2 subplots
        mfig[0,0].image(...) # Plots at the top-left
        mfig[1,1].image(...) # Plots at the bottom-right

    Additional features:
        - In-built cursor tracking (Hotkey V to toggle modes)
        - In-built subplot minimization/maximization (Double-click/Esc)
        - In-built pixel magnetization (Hotkey L)
        - Status bar for displaying information
    """
    FIGURE_INDEX = 1

    def __init__(self, *args, **kwargs):
        """
        Instantiate a new PgFigure, with a default single subplot.

        All input arguments are passed to pg.GraphicsLayoutWidget().
        """
        # Ensure QApplication exists before creating any widgets
        # TODO: check if there's a better way rather than always making a QApp?
        pg.mkQApp()

        self._figIndex = self._getFigureIndex()
        title = kwargs.pop("title", f"PgFigure_{self._figIndex}")
        super().__init__()
        self.setWindowTitle(title)

        # Create the graphics widget and set as central widget
        self._graphicsWidget = pg.GraphicsLayoutWidget(*args, **kwargs)
        self._graphicsWidget.setAntialiasing(False)
        self.setCentralWidget(self._graphicsWidget)

        self._plts = np.empty((0, 0), dtype=PgPlotItem)
        self._currPlotIndex = np.array([0, 0], dtype=np.uint8)
        self.setPlotGrid(1, 1) # Default to having a single plot

        self._isMaximized = False

        self._keybuffer = KeyBufferCoordinates()
        self._keybuffer.bufferChanged.connect(self._onKeyBufferChanged)
        self._viewBoxStatus = QtWidgets.QLabel("")
        self.statusBar().addPermanentWidget(self._viewBoxStatus)

    def dispose(self) -> None:
        """
        Permanently destroy this figure and release its plot data immediately.

        Closing or deleting a PgFigure normally leaves Python reference cycles
        between the figure, its PgPlotItems, and Qt signal callbacks. Those
        cycles can retain large objects such as PgPlotItem._imgData after the
        window has closed. This explicit disposal method was chosen instead of
        changing the existing parent references and callback ownership to weak
        references, which would require a wider and more error-prone lifecycle
        refactor throughout the interactive plotting code.

        The figure must not be used after this method returns. Calling dispose
        again on the same Python wrapper is safe and has no effect.
        """
        # An invalid wrapper means that this figure has already been disposed.
        if not shiboken6.isValid(self):
            return

        # Close the visible window before tearing down its Python-owned state.
        self.close()

        # Release the Python references that own PgPlotItems and the graphics
        # widget; these objects can otherwise retain image and overlay arrays.
        self._plts = np.empty((0, 0), dtype=object)
        self._graphicsWidget = None

        # Destroy the underlying QMainWindow immediately rather than scheduling
        # deferred deletion through QObject.deleteLater().
        shiboken6.delete(self)

    # Forward unknown attributes to the graphics widget
    def __getattr__(self, name):
        # Avoid infinite recursion during init
        if '_graphicsWidget' not in self.__dict__:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        return getattr(self._graphicsWidget, name)

    @property
    def graphicsWidget(self) -> pg.GraphicsLayoutWidget:
        """Return the underlying GraphicsLayoutWidget."""
        return self._graphicsWidget

    def _getFigureIndex(self) -> int:
        index = PgFigure.FIGURE_INDEX
        # Increment static var for next figure
        PgFigure.FIGURE_INDEX += 1
        return index

    def __getitem__(self, idx: tuple | int) -> PgPlotItem:
        """
        Return the indexed plot from the grid of plots.
        """
        return self._plts[idx]

    @property
    def plt(self) -> PgPlotItem:
        """
        Returns the lone PgPlotItem (subplot).
        This is primarily used as syntactic sugar when there is only 1 subplot,
        although indexing (e.g. fig[0,0]) still works.

        Throws an error if there are multiple subplots.
        """
        if self._plts.size != 1:
            raise ValueError(".plt can only be used when there is only 1 plot!")
        return self._plts[0,0]

    @property
    def plts(self) -> np.ndarray:
        """
        Returns all subplots.
        To do a simple iteration over all of them, use np.nditer(..., ['refs_ok'])
        and then use .item() to get the object (the PgPlotItem).
        """
        return self._plts

    def setPlotGrid(
        self,
        rows: int,
        cols: int,
        linkX: bool = False,
        linkY: bool = False,
        aspectLocked: bool = False,
        xlabel: str | None = None,
        ylabel: str | None = None
    ):
        """
        Creates multiple subplots in a grid.

        Parameters
        ----------
        rows : int
            Number of rows of subplots.

        cols : int
            Number of columns of subplots.

        linkX : bool
            Whether to globally link all subplots' x-axes.

        linkY : bool
            Whether to globally link all subplots' y-axes.

        aspectLocked : bool
            Whether to globally lock all aspect ratios i.e. 'equal' aspect ratio.

        xlabel : str
            Common x-axis label for all subplots. X-axis labels use the 'bottom' axis.

        ylabel : str
            Common y-axis label for all subplots. Y-axis labels use the 'left' axis.
        """
        self.clear() # pyright: ignore
        self._plts = np.empty((rows, cols), dtype=object)
        for i, j in np.ndindex(self._plts.shape):
            plt = PgPlotItem(self.addPlot(row=i, col=j), self) # pyright: ignore
            if aspectLocked:
                plt.setAspectLocked()
            if linkX and (i + j > 0):
                plt.setXLink(self._plts[0, 0])
            if linkY and (i + j > 0):
                plt.setYLink(self._plts[0, 0])
            if xlabel is not None:
                plt.setLabel('bottom', xlabel)
            if ylabel is not None:
                plt.setLabel('left', ylabel)
            # Disable ViewBox key handling, go straight to our custom handling
            # This disables the Ctrl -/+ zoom and Ctrl A reset, but that's only used
            # in mouseRect mode anyway which i don't intend to target
            plt.vb.keyPressEvent = lambda ev: self.keyPressEvent(ev)
            # TODO: if both links specified then enable across subplot mouse tracking
            self._plts[i, j] = plt

    def keyPressEvent(self, ev):
        curPlt = self[self._currPlotIndex[0], self._currPlotIndex[1]]
        key = self._keybuffer.parseKey(ev.key())
        if key is None:
            return

        # Check if buffer is frozen first (G-commands)
        if self._keybuffer.frozen:
            # GG: go/zoom to coordinates
            if ev.key() == Qt.Key.Key_G:
                coords = self._keybuffer.flushCoordinates()
                curPlt.zoomTo(coords)
            # GC: change the colorbar range
            elif ev.key() == Qt.Key.Key_C:
                lower, upper = self._keybuffer.flushRange()
                origLower, origUpper = curPlt.cbar.levels()
                lower = origLower if lower is None else lower
                upper = origUpper if upper is None else upper
                curPlt.cbar.setLevels((lower, upper))
            # GN: jump to a one-based view-box index
            elif ev.key() == Qt.Key.Key_N:
                index = self._keybuffer.flushInteger()
                if index is not None:
                    curPlt.navigateViewBoxTo(index - 1)
            # GZ: add threshold linear coordinates based on first line plot
            # NOTE: this specifically targets the first line plot,
            # so the onus is on the caller to plot the intended line first
            elif ev.key() == Qt.Key.Key_Z:
                lower, upper = self._keybuffer.flushRange()
                if lower is not None or upper is not None:
                    print(f"range is {lower}:{upper}")
                    # get first plot
                    item = curPlt.listDataItems()[0]
                    x, y = item.getData()
                    colorScheme = (
                        (pg.mkPen("r"), pg.mkBrush(255,0,0,50)),
                        (pg.mkPen("g"), pg.mkBrush(0,255,0,50)),
                        (pg.mkPen("b"), pg.mkBrush(0,0,255,50)),
                    )
                    ci = curPlt._rangedLinearRegionColourCount % len(colorScheme) # rotate colours simply
                    curPlt._rangedLinearRegionColourCount += 1

                    curPlt._rangedLinearRegions.extend(curPlt.rangedLinearRegion(
                        x, y, lowerBound=lower, upperBound=upper,
                        pen=colorScheme[ci][0], brush=colorScheme[ci][1]
                    ))
            # GX: remove all threshold linear regions
            elif ev.key() == Qt.Key.Key_X:
                # print(curPlt._rangedLinearRegions)
                for item in curPlt._rangedLinearRegions:
                    curPlt.removeItem(item)
                curPlt._rangedLinearRegions = []
            # GD: remove all annotations
            elif ev.key() == Qt.Key.Key_D:
                curPlt.clearAnnotations()

            # Always unfreeze at the end
            self._keybuffer.unfreeze()
        # Normal key handling (not frozen)
        elif ev.key() == Qt.Key.Key_G:
            # First G: freeze the buffer, wait for next key
            self._keybuffer.freeze()
        elif ev.key() == Qt.Key.Key_V:
            # Toggle cursor mode between position and value (all plots)
            for plt in np.nditer(self.plts, ['refs_ok']):
                plt.item()._rotateCursorMode() # pyright: ignore
        elif ev.key() == Qt.Key.Key_C:
            # Toggle text colour (all plots)
            for plt in np.nditer(self.plts, ['refs_ok']):
                plt.item()._toggleTextColour() # pyright: ignore
        elif ev.key() == Qt.Key.Key_Escape and self._isMaximized:
            self.subplotMinimize()
        elif ev.key() == Qt.Key.Key_I:
            curPlt._toggleImage()
        elif ev.key() == Qt.Key.Key_L:
            # Toggle magnetized cursor locks (all plots)
            for plt in np.nditer(self.plts, ['refs_ok']):
                plt.item()._toggleLockedPointing() # pyright: ignore
        elif ev.key() == Qt.Key.Key_H:
            helpbox = self._makeHelpDialog()
            helpbox.exec()
        elif ev.key() == Qt.Key.Key_P:
            ViewportStateDialog(curPlt, self).exec()
        elif ev.key() == Qt.Key.Key_B:
            # Toggle status bar visibility
            sb = self.statusBar()
            sb.setVisible(not sb.isVisible())
        elif ev.key() == Qt.Key.Key_R:
            # Toggle ROI
            curPlt._toggleROI() # pyright: ignore
        elif ev.key() == Qt.Key.Key_M:
            # Toggle minimap
            curPlt._toggleMinimap() # pyright: ignore
        elif ev.key() == Qt.Key.Key_A:
            # Toggle aspect ratio locking
            isLocked = curPlt.vb.getState()['aspectLocked']
            curPlt.setAspectLocked(not isLocked)
        elif ev.key() == Qt.Key.Key_T:
            # Toggle targeting for all plots
            for plt in np.nditer(self.plts, ['refs_ok']):
                plt.item()._toggleTargeting() # pyright: ignore
        elif ev.key() == Qt.Key.Key_Shift:
            # Mirror cursor and target
            self._mirrorCursorAndTarget(True)
        elif ev.key() == Qt.Key.Key_O:
            # Toggle measure line
            curPlt._toggleMeasureLineMode()
        elif ev.key() == Qt.Key.Key_N:
            # Navigate runtime-supplied predefined view boxes
            curPlt.navigateViewBox(-1 if ev.text() == "N" else 1)
        elif ev.key() == Qt.Key.Key_X:
            # Scatter points take priority over the image beneath them
            hit = curPlt._nearestScatterPoint(curPlt._cursorPos)
            if hit is not None:
                # Remove annotation if already exists, otherwise add one
                if not curPlt.removeAnnotation(hit):
                    curPlt.annotateScatterPoint(*hit)
            else:
                _, index = curPlt._getLockedPosition(curPlt._cursorPos)
                if index is not None:
                    rowcolindex = (int(index[1]), int(index[0])) # swap to row/col
                    # Remove annotation if already exists, otherwise add one
                    if not curPlt.removeAnnotation(rowcolindex):
                        curPlt.annotate(rowcolindex) # note the swapped order
        else:
            # Key not handled by us, let Qt propagate it
            return super().keyPressEvent(ev)

        # If we handled the key, accept it to prevent double-firing
        ev.accept()

    def keyReleaseEvent(self, ev):
        if ev.key() == Qt.Key.Key_Shift:
            # Mirror cursor and target
            self._mirrorCursorAndTarget(False)
        else:
            # Key not handled by us, let Qt propagate it
            return super().keyReleaseEvent(ev)

    def _makeHelpDialog(self):
        helpbox = QMessageBox()
        helpbox.setWindowTitle("Hotkeys")
        helpText = """
h: Show this help window
p: Copy or set the hovered subplot's plot state (viewport, ROI, etc.)
v: Rotate cursor's text modes (position / data / none)
c: Toggle cursor text colour
l: Toggle magnetized cursor locks
b: Toggle status bar
a: Toggle aspect ratio lock
i: Toggle image visibility
r: Toggle ROI
t: Toggle targeting crosshair (will follow current magnetization)
o: Toggle measure line
x: Add/remove annotation over current scatter point or image pixel
Esc: Restore all subplots when maximized
n/N: Go to next/previous predefined view box
<number>gn: Go to a specific predefined view box

gg: Zoom to coordinates; enter x,y before pressing g
   Each coordinate may be a point (x), range (x1:x2), or empty
   (for example: 100,200 or 50:150,)
<low>:<high>gc: Change the colorbar range; enter lower:upper before pressing c
   Either bound may be empty (for example: :100 or 0.1:)
<low>:<high>gz: Add regions for y values within an inclusive range
   Enter lower:upper before pressing z; either bound may be empty
gx: Remove all ranged linear regions
gd: Remove all annotations
"""
        helpbox.setText(helpText)
        return helpbox

    def _mirrorCursorAndTarget(self, enabled: bool):
        # TODO: take current plot and apply the same cursor/target
        # positions to other plots, along with toggling visibility
        # print(f"_mirrorCursorAndTarget {enabled}")
        pass

    def subplotMaximize(self):
        """
        Maximize the currently hovered subplot to fill the whole figure window.

        Removing and re-adding a PlotItem in a GraphicsLayout can change its
        visible x/y bounds. We snapshot the current view range first and restore
        it after moving the PlotItem to the full-window cell.
        """
        i, j = self._currPlotIndex
        pgPlt = self[i,j]
        plt = pgPlt.base

        # Capture the current visible range and linked masters before
        # moving the PlotItem, so we can put it back exactly afterwards.
        self._maximizeState = {
            'index': (i, j),
            'range': pgPlt.viewRange(),
            'links': (pgPlt.vb.linkedView(0), pgPlt.vb.linkedView(1)),
        }

        # wipe layout, items are still cached
        self.clear() # pyright:ignore
        self.addItem(plt, row=0, col=0) # pyright: ignore

        # Restore the captured range in the new full-window cell
        xRange, yRange = self._maximizeState['range']
        pgPlt.setRange(xRange=xRange, yRange=yRange, padding=0)

        self._isMaximized = True
        self.setWindowTitle(self.windowTitle() + f"[{i},{j}]")

    def subplotMinimize(self):
        """
        Restore the maximized subplot back into the grid.

        The maximized subplot's visible range may have changed while it filled
        the whole window (e.g. user zoom/pan or aspect-ratio adjustments). We
        record its range before rebuilding the grid and restore it afterwards,
        leaving all other subplots untouched.
        """
        maxIdx = self._maximizeState['index']
        target = self[maxIdx]
        targetRange = target.viewRange()

        self.clear() # pyright:ignore
        for (i, j), plt in np.ndenumerate(self._plts):
            self.addItem(plt.base, row=i, col=j) # pyright:ignore

        xR, yR = targetRange
        target.setRange(xRange=xR, yRange=yR, padding=0)

        self._isMaximized = False
        # Reset the window title
        title = self.windowTitle()
        sidx = title.rfind('[')
        self.setWindowTitle(title[:sidx])

    def mouseClicked(self, evt):
        if evt.double() and not self._isMaximized and self._plts.size > 1:
            self.subplotMaximize()

        curPlt = self[self._currPlotIndex[0], self._currPlotIndex[1]]
        # Handle measure line automatically
        # (will no-op internally if not in measure line mode)
        coords = curPlt.vb.mapSceneToView(evt.scenePos()) # pyright: ignore
        curPlt._changeMeasureLine(coords)

    def mouseMoved(self, evt: QPointF):
        curPlt = None
        # NOTE: when maximized, it seems like the sceneBoundingRect
        # is inaccurate, so we force it
        if self._isMaximized:
            curPlt = self._plts[self._currPlotIndex[0], self._currPlotIndex[1]]
        else:
            found = False
            for i in range(self._plts.shape[0]):
                for j in range(self._plts.shape[1]):
                    plt = self._plts[i,j]

                    if plt.sceneBoundingRect().contains(evt): # pyright: ignore
                        # Cache that this is the currently hovered plot
                        self._currPlotIndex[:] = [i, j]
                        curPlt = plt
                        # print(f"in {i},{j}")
                        found = True
                        break
                if found:
                    break

        if curPlt is not None:
            coords = curPlt.vb.mapSceneToView(evt) # pyright: ignore
            # Cache internal cursor position
            curPlt._setCursorPositionInPlot(coords) # pyright: ignore
            curPlt.mouseLabel.show() # pyright: ignore
            # Update text and position
            curPlt._setMouseLabelTextAndPos() # pyright: ignore
            # Hide cursors for other plots
            self._hideInactivePlotCursors()

            # Handle targeting
            curPlt.target.show() # pyright: ignore
            curPlt._handleTargeting() # pyright: ignore
            # Hide targets for other plots
            self._hideInactivePlotTargets()

    def _hideInactivePlotCursors(self):
        for index, plt in np.ndenumerate(self.plts):
            # Match everything except current plot
            if not np.array_equal(index, self._currPlotIndex):
                plt.mouseLabel.hide()

    def _hideInactivePlotTargets(self):
        for index, plt in np.ndenumerate(self.plts):
            # Match everything except current plot
            if not np.array_equal(index, self._currPlotIndex):
                plt.target.hide()

    def resizeEvent(self, evt):
        # TODO: handle the custom resizing in the PgPlotItems
        for plt in np.nditer(self.plts, flags=['refs_ok']):
            plt.item().repositionMinimap()
        super().resizeEvent(evt)

    def _onKeyBufferChanged(self):
        s = self._keybuffer.string
        self.statusBar().showMessage(s)

    def _onViewBoxChanged(self, index: int | None, count: int | None):
        if index is None or count is None:
            self._viewBoxStatus.clear()
        else:
            self._viewBoxStatus.setText(f"{index + 1}/{count}")


if __name__ == "__main__":
    import sys
    closeAllFigs()

    if len(sys.argv) > 1:
        length = int(sys.argv[1])
        rows = length
        cols = length + 2
    else:
        rows = 3
        cols = 5
        length = 7
    x = np.arange(rows * cols).reshape((rows, cols))
    f = PgFigure()
    f.plt.image(x)
    f.plt.setAspectLocked()
    f.plt.rectangle((-1,-1), (cols + 1, rows + 1))
    f.show()
    # Try overlaying segments
    segments = np.array([
        [0, 0, 1],
        [2, 2, 4]
    ])
    f.plt.overlaySegmentsOnImage(segments)

    # try custom circles
    ellipseItem = f.plt.ellipses(np.array([[0,0,1,1], [3,3,2,1]]))
    ellipseItem.addEllipse(np.array([1,1,2,3]), pg.mkPen("w"))
    circleItem = f.plt.circles(np.array([[2,2,0.1],[2,3,0.1]]), pg.mkPen("b"))
    circleItem.addEllipse(np.array([4,4,1,1]), pg.mkPen("m"))

    if length <= 7:
        f2 = PgFigure()
        y = np.arange(length*length)
        y = y % 2
        y = y.reshape((length, length))
        f2.plt.image(y, cmap=None)
        f2.show()

        f3 = PgFigure()
        z = y.copy().astype(np.float32)
        z[0,0] = np.nan
        z[-1,-1] = np.nan
        f3.plt.image(z, includeLegend = True)
        f3[0,0].plot([1,1],[2,2],name="test?") # Just to show legend
        f3.show()

        f4 = PgFigure()
        f4.setPlotGrid(2,2,True,True,True,xlabel='x',ylabel='y')
        # print(f4.plt)
        f4.show()
        data = np.arange(2*2).reshape((2,2)).astype(np.float32)
        titles = ["A", "AA"*10, "AAA"*10, "AAAA"]
        for (i, j), plt in np.ndenumerate(f4.plts):
            datac = data.copy()
            datac[i,j] = np.nan
            plt.image(datac)
            plt.cbar.setLevels((1,2))
            plt.setTitle(titles[i*2+j])
            # print(plt.vb.viewPos())
            # print(plt.pos())
            # print(plt.vb.boundingRect())


    forceShow()
