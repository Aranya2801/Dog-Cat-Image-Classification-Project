from dogcat.data import ImageList, build_transforms, make_splits, subsample


def test_splits_are_stratified_and_disjoint(fake_dataset, tmp_path):
    s = make_splits(fake_dataset, tmp_path / "s.json", val_size=10, seed=0)
    assert len(s["val"]) == 10 and len(s["train"]) == 30 and len(s["test"]) == 12
    assert sum(lbl for _, lbl in s["val"]) == 5
    train_paths = {p for p, _ in s["train"]}
    assert not train_paths & {p for p, _ in s["val"]}
    assert all("validation" in p for p, _ in s["test"])


def test_splits_reproducible(fake_dataset, tmp_path):
    a = make_splits(fake_dataset, tmp_path / "a.json", val_size=10, seed=3)
    b = make_splits(fake_dataset, tmp_path / "b.json", val_size=10, seed=3)
    assert a == b


def test_subsample_balanced(fake_dataset, tmp_path):
    s = make_splits(fake_dataset, tmp_path / "s.json", val_size=10)
    sub = subsample(s["train"], 0.2, seed=0)
    assert len(sub) == 6 and sum(lbl for _, lbl in sub) == 3


def test_dataset_with_cache(fake_dataset, tmp_path):
    s = make_splits(fake_dataset, tmp_path / "s.json", val_size=10)
    cfg = {"img_size": 48}
    ds = ImageList(s["train"], build_transforms(cfg, train=True), cache_size=56)
    x, y = ds[0]
    assert x.shape == (3, 48, 48) and y in (0, 1)
    assert min(ds.cache[0].size) == 56
