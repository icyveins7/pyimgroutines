import unittest

from pyimgroutines.plots import PgFigure


class ROILabelTests(unittest.TestCase):
    def setUp(self):
        self.figure = PgFigure()

    def tearDown(self):
        self.figure.dispose()

    def test_label_is_anchored_outside_roi_top_left_when_resized(self):
        plot = self.figure.plt
        roi = plot.roi
        label = plot._roiLabel

        self.assertIs(label.parentItem(), roi)
        self.assertEqual(label.textItem.toPlainText(), "ROI")
        self.assertEqual((label.anchor.x(), label.anchor.y()), (0, 1))

        roi.setSize((10, 20))

        self.assertAlmostEqual(label.pos().x(), 0)
        self.assertAlmostEqual(label.pos().y(), roi.size().y())


if __name__ == "__main__":
    unittest.main()
