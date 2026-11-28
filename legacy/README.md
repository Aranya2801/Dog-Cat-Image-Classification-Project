# v1: Keras CNN

This is the first version of the project, kept here unchanged except that I
removed the `pip install` cells. It's a two-conv-layer CNN on 64x64 images,
trained with `ImageDataGenerator` on 8,000 images.

It got to ~80% on its "test" set, but that same set was passed as
`validation_data` during training, so the number was picked by looking at the
test data. That's one of the things v2 fixes. The architecture is ported 1:1
to PyTorch as `KerasBaselineCNN` in `dogcat/models.py` so it can be compared
with everything else on the same split.
