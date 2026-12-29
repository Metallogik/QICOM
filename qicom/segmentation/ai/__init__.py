"""AI-assisted segmentation: NVIDIA C-RADIOv5-B with SAM's mask decoder, run locally.

Given an image and a window, it returns regions; it never decides which to
keep, names nothing and measures nothing. In the order a request runs through:

- `weights` fetches the model once, on request, and verifies it;
- `network` is the model: an encoder that reads a slice, and a decoder that
  answers a point on it with candidate outlines;
- `engine` asks the network the right questions: a grid of points to find
  every region, the user's points to outline one structure, the features
  under a point to show what resembles it, slice after slice on a volume;
- `regions` joins what was found on neighbouring slices into one set.

The GUI is one tool (qicom.gui.tools.ai_segmenter), which the quantitative and
radiomics workflows open as a window (qicom.gui.widgets.ai_segmentation_dialog)
to turn the labels chosen by the user into their own ROIs.

The package imports without torch; only `network` and what runs it need it.
"""
