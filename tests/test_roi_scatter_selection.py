import unittest

import numpy as np
import pyqtgraph as pg

from pyimgroutines.plots import PgFigure


class ROIScatterSelectionTests(unittest.TestCase):
    def setUp(self):
        self.figure = PgFigure()

    def tearDown(self):
        self.figure.dispose()

    def test_get_selected_scatter_data_for_scatter_and_plot_data_items(self):
        plot = self.figure.plt
        scatter_item = plot.scatter(
            np.array([0, 1, 2.1, -1]),
            np.array([1, 2, 1, 1]),
        )
        plot_data_item = plot.scatterPlot(
            np.array([2, 4, 0]),
            np.array([2, 0, 4]),
            symbol="o",
        )
        roi = pg.ROI((0, 0), size=(2, 2))
        items = {
            "nearest": scatter_item,
            "plot": plot_data_item,
        }

        selected = plot.getROIselectedScatterData(
            items=items,
            roi=roi,
        )

        self.assertEqual(list(selected), list(items))
        np.testing.assert_array_equal(
            selected["nearest"],
            [[0, 1], [1, 2]],
        )
        np.testing.assert_array_equal(
            selected["plot"],
            [[2, 2]],
        )

    def test_get_selected_data_from_full_hybrid_and_restricted_sources(self):
        plot = self.figure.plt
        points = np.array([
            [0.5, 0.5],
            [1.5, 1.5],
            [4.5, 4.5],
        ])
        hybrid = plot.hybridscatter(
            points,
            tile_size=2,
            img_dims=(16, 16),
        )
        restricted = plot.restrictedscatter(points, tile_size=2)
        roi = pg.ROI((0, 0), size=(2, 2))

        selected = plot.getROIselectedScatterData(
            {"hybrid": hybrid, "restricted": restricted},
            roi=roi,
        )

        np.testing.assert_array_equal(selected["hybrid"], points[:2])
        np.testing.assert_array_equal(selected["restricted"], points[:2])

    def test_scatter_selection_item_names_must_be_strings(self):
        plot = self.figure.plt
        item = plot.scatter(np.array([0.5]), np.array([0.5]))
        roi = pg.ROI((0, 0), size=(1, 1))

        with self.assertRaisesRegex(TypeError, "names must be strings"):
            plot.getROIselectedScatterData({1: item}, roi=roi)
        with self.assertRaisesRegex(TypeError, "names must be strings"):
            plot.configureOnROIchangeFinishedScatters({1: item})

    def test_roi_label_counts_scatter_points_and_ignores_image_selection(self):
        plot = self.figure.plt
        image_selection = np.arange(6).reshape(2, 3)
        scatter_selection = {
            "cells": np.zeros((3, 2)),
            "peaks": np.zeros((1, 2)),
        }

        plot.updateROILabel(image_selection, scatter_selection)

        self.assertEqual(
            plot._roiLabel.textItem.toPlainText(),
            "ROI: 3(cells) / 1(peaks)",
        )

        plot.updateROILabel(image_selection, None)
        self.assertEqual(plot._roiLabel.textItem.toPlainText(), "ROI")
        plot.updateROILabel(image_selection, {})
        self.assertEqual(plot._roiLabel.textItem.toPlainText(), "ROI")

    def test_configured_scatter_selection_emits_on_roi_change_finished(self):
        plot = self.figure.plt
        plot.image(np.arange(25).reshape(5, 5), addHalfPixelBorder=False)
        scatter_item = plot.scatter(
            np.array([0.5, 1.5, 3.5]),
            np.array([0.5, 1.5, 3.5]),
        )
        roi = plot.roi
        roi.setPos((0, 0))
        roi.setSize((1, 1))
        plot.addItem(roi)
        plot.configureOnROIchangeFinishedScatters({"cells": scatter_item})
        emitted = []
        plot.sigROIscatterSelectionChangeFinished.connect(emitted.append)

        plot.onROIchangeFinished()

        self.assertEqual(len(emitted), 1)
        np.testing.assert_array_equal(emitted[0]["cells"], [[0.5, 0.5]])
        self.assertEqual(
            plot._roiLabel.textItem.toPlainText(),
            "ROI: 1(cells)",
        )

        plot.configureOnROIchangeFinishedScatters(None)
        plot.onROIchangeFinished()
        self.assertEqual(len(emitted), 1)

    def test_configured_scatter_selection_emits_without_an_image(self):
        plot = self.figure.plt
        scatter_item = plot.scatter(np.array([0.5, 1.5]), np.array([0.5, 1.5]))
        roi = plot.roi
        roi.setPos((0, 0))
        roi.setSize((1, 1))
        plot.addItem(roi)
        plot.configureOnROIchangeFinishedScatters({"cells": scatter_item})
        emitted = []
        plot.sigROIscatterSelectionChangeFinished.connect(emitted.append)

        plot.onROIchangeFinished()

        self.assertEqual(len(emitted), 1)
        np.testing.assert_array_equal(emitted[0]["cells"], [[0.5, 0.5]])


if __name__ == "__main__":
    unittest.main()
