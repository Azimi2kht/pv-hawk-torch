Finetuning the Mask R-CNN Model
===============================

The model is trained with PyTorch using the same Grid Annotation Tool dataset:
``images_radiometric`` contains 16-bit IR TIFFs or RGB JPEGs; ``annotations``
contains JSON with ``pv_modules`` (or ``grid_cells``), ``corners`` and ``truncated``.

From the repository root::

    python -m pvhawk_torch.training --train /data/train --val /data/val \
      --weights extractor/segmentation/weights/mask_rcnn_pv_modules_0120.pth \
      --output outputs/heads --mode ir --layers heads --epochs 30 --device cuda

Then fine-tune all layers from the resulting checkpoint with ``--layers all``
and ``--learning-rate 0.0001``. The notebook ``extractor/segmentation/train.ipynb``
provides training, mAP/F1 evaluation, and visualization. Batch normalization
remains frozen, matching the original PV configuration.

For COCO initialization, run ``python -m pvhawk_torch.download_weights --model coco``
and supply its converted weights with ``--coco``. This excludes the three
class-dependent output layers when initializing the two-class model.

Checkpoints are ordinary ``.pth`` state dictionaries; select them using
``segment_pv_modules.weights_file_ir`` or ``weights_file_rgb`` in YAML.
Training uses SGD, five Mask R-CNN task losses and clipped gradients. Exact
historical random augmentation/optimizer trajectories are not reproducible
across frameworks; no training-parity claim is made.
