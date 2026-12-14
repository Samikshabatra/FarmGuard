from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from farmguard.config import PROJECT_ROOT, load_config
from farmguard.data.dataset import add_night_flag, class_weights
from farmguard.data.lila_index import build_index
from farmguard.data.preprocess import is_grayscale, to_model_input
from farmguard.data.split import assign_group_splits, check_split
from farmguard.data.taxonomy import is_night_hour, map_classes


def lila_row(
    url: str,
    common: str,
    family: str = "",
    genus: str = "",
    order: str = "",
    species: str = "",
    cls: str = "mammalia",
    loc: str = "L1",
    ds: str = "ds",
) -> dict:
    return {
        "dataset_name": ds,
        "url_gcp": url,
        "image_id": url,
        "sequence_id": "s" + url,
        "location_id": loc,
        "frame_num": "0",
        "datetime": "2020-01-01 23:10:00",
        "annotation_level": "image",
        "original_label": common,
        # Real LILA empty frames carry the label only in original_label; taxonomy is blank.
        "common_name": "" if common == "empty" else common,
        "species": species,
        "genus": genus,
        "family": family,
        "order": order,
        "class": cls,
    }


def test_taxonomy_rules_first_match_wins(cfg: dict) -> None:
    df = pd.DataFrame(
        [
            lila_row("a", "Asian Elephant", family="Elephantidae", order="Proboscidea"),
            lila_row("b", "wild boar", family="Suidae"),
            lila_row("c", "nilgai", family="Bovidae", genus="Boselaphus"),
            lila_row("d", "cattle", family="Bovidae", genus="Bos"),
            lila_row("e", "rhesus macaque", family="Cercopithecidae", order="Primates"),
            lila_row("f", "human", order="Primates", species="Homo sapiens"),
            lila_row("g", "empty", cls=""),
            lila_row("h", "bird", cls="aves"),
        ]
    )
    got = list(map_classes(df, cfg["taxonomy_rules"]))
    assert got == [
        "elephant",
        "wild_boar",
        "deer_antelope",
        "other_animal",
        "primate",
        "human",
        "empty",
        None,
    ]


@pytest.mark.parametrize(
    "hour,expected",
    [
        (19, True),
        (23, True),
        (0, True),
        (5, True),
        (6, False),
        (12, False),
        (18, False),
        (None, None),
    ],
)
def test_night_window_wraps_midnight(hour, expected) -> None:
    assert is_night_hour(hour, (19, 6)) is expected


def test_night_flag_falls_back_to_grayscale() -> None:
    df = pd.DataFrame(
        {
            "datetime": ["2020-01-01 22:00:00", "2020-01-01 12:00:00", None],
            "is_gray": [False, True, True],
        }
    )
    assert list(add_night_flag(df, (19, 6))) == [True, False, True]


def test_location_split_has_no_leakage_and_is_deterministic() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "group": [f"g{rng.integers(40)}" for _ in range(2000)],
            "fg_class": rng.choice(["elephant", "empty", "human"], 2000),
        }
    )
    a = assign_group_splits(df, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=3)
    b = assign_group_splits(df, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=3)
    assert (a == b).all()
    df["split"] = a
    assert (df.groupby("group")["split"].nunique() == 1).all()
    assert check_split(df, min_per_class=5) == []
    frac = df["split"].value_counts(normalize=True)
    assert 0.55 < frac["train"] < 0.85


def test_check_split_reports_leak() -> None:
    df = pd.DataFrame(
        {
            "group": ["a", "a", "b", "c"],
            "fg_class": ["x"] * 4,
            "split": ["train", "test", "val", "test"],
        }
    )
    assert any("more than one split" in p for p in check_split(df, 1))


def test_build_index_balances_and_resolves_multilabel(tmp_path) -> None:
    cfg = load_config(PROJECT_ROOT / "configs" / "baseline.yaml")
    cfg["data"]["max_per_class"] = {"elephant": 5, "empty": 3, "other_animal": 2}
    cfg["data"]["max_per_location_per_class"] = 4
    cfg["data"]["datasets"] = []  # plain per-class sampling here; matching is tested below
    cfg["data"]["match_dataset_mix"] = []
    rows = [
        lila_row(f"e{i}", "elephant", family="Elephantidae", loc=f"L{i % 3}") for i in range(30)
    ]
    rows += [lila_row(f"m{i}", "empty", cls="") for i in range(20)]
    # same image labelled zebra AND elephant -> must become elephant
    rows += [
        lila_row("multi", "zebra", family="Equidae"),
        lila_row("multi", "elephant", family="Elephantidae", loc="L9"),
    ]
    zpath = tmp_path / "lila.csv.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("lila.csv", pd.DataFrame(rows).to_csv(index=False))
    idx = build_index(zpath, cfg, chunksize=7)
    counts = idx["fg_class"].value_counts()
    assert counts["elephant"] == 5 and counts["empty"] == 3
    assert idx["image_key"].is_unique
    assert (idx.groupby(["fg_class", "group"]).size() <= 4).all()
    again = build_index(zpath, cfg, chunksize=11)  # order/chunking must not change the sample
    assert sorted(idx["image_key"]) == sorted(again["image_key"])
    multi = idx[idx["image_key"] == "multi"]
    assert multi.empty or multi["fg_class"].iloc[0] == "elephant"


def test_build_index_allowlist_and_matched_dataset_mix(tmp_path) -> None:
    cfg = load_config(PROJECT_ROOT / "configs" / "baseline.yaml")
    cfg["data"]["datasets"] = ["A", "B"]
    cfg["data"]["match_dataset_mix"] = ["empty"]
    cfg["data"]["max_per_class"] = {"elephant": 10, "empty": 10}
    cfg["data"]["max_per_location_per_class"] = 100
    rows = [lila_row(f"eA{i}", "elephant", family="Elephantidae", ds="A") for i in range(8)]
    rows += [lila_row(f"eB{i}", "elephant", family="Elephantidae", ds="B") for i in range(2)]
    rows += [lila_row(f"eC{i}", "elephant", family="Elephantidae", ds="C") for i in range(9)]
    for ds in ("A", "B", "C"):  # plenty of empty frames everywhere
        rows += [lila_row(f"m{ds}{i}", "empty", cls="", ds=ds) for i in range(50)]
    zpath = tmp_path / "lila.csv.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("lila.csv", pd.DataFrame(rows).to_csv(index=False))
    idx = build_index(zpath, cfg, chunksize=13)
    assert "C" not in set(idx["dataset_name"])  # not on the allowlist
    empty = idx[idx["fg_class"] == "empty"]["dataset_name"].value_counts()
    assert empty.to_dict() == {"A": 8, "B": 2}  # copies the elephants' 80/20 dataset mix


def test_preprocess_shapes_and_gray_detection() -> None:
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    rgb[..., 0] = 200
    gray = np.full((120, 160, 3), 90, dtype=np.uint8)
    assert not is_grayscale(rgb)
    assert is_grayscale(gray)
    assert is_grayscale(Image.fromarray(gray[..., 0]))
    out = to_model_input(rgb, 96)
    assert out.shape == (96, 96) and out.dtype == np.uint8


def test_class_weights_upweight_rare_classes() -> None:
    y = np.array([0] * 90 + [1] * 10)
    w = class_weights(y, 2)
    assert w[1] > w[0]
    assert np.isclose(np.mean([w[int(c)] for c in y]), 1.0)


def test_cached_images_keep_night_proxy_from_first_download(cfg: dict, tmp_path) -> None:
    from farmguard.data.download import download_all, local_name

    index = pd.DataFrame(
        {
            "fg_class": ["elephant", "elephant"],
            "image_key": ["a", "b"],
            cfg["data"]["url_column"]: ["http://unused/a", "http://unused/b"],
        }
    )
    for key in ("a", "b"):  # both already cached, stored copies are grayscale
        dest = tmp_path / "elephant" / local_name(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (8, 8)).save(dest)
    previous = pd.DataFrame({"image_key": ["a"], "is_gray": [False]})
    out = download_all(index, cfg, tmp_path, previous).set_index("image_key")
    assert out.loc["a", "is_gray"] == False  # noqa: E712 - colour daytime frame stays daytime
    assert pd.isna(out.loc["b", "is_gray"])  # unknown, not wrongly "night"


def test_extra_sources_do_not_move_lila_split() -> None:
    from farmguard.data.dataset import build_manifest

    cfg = load_config(PROJECT_ROOT / "configs" / "res112_human.yaml")
    cfg["data"]["min_per_class_eval"] = 0
    rng = np.random.default_rng(1)
    classes = ["elephant", "wild_boar", "empty", "other_animal"]
    lila = pd.DataFrame(
        {
            "fg_class": rng.choice(classes, 400),
            "group": [f"loc{i}" for i in rng.integers(0, 40, 400)],
            "ok": True,
            "datetime": "2020-01-01 22:00:00",
        }
    )
    coco = pd.DataFrame(
        {
            "fg_class": ["human"] * 60 + ["empty"] * 60,
            "group": [f"COCO/{i}" for i in range(120)],
            "ok": True,
            "is_gray": False,
        }
    )
    webcam = pd.DataFrame(
        {"fg_class": ["human"] * 10, "group": "webcam/s1", "ok": True, "is_gray": False}
    )
    base, _ = build_manifest(lila, cfg)
    full, _ = build_manifest(lila, cfg, [(coco, "auto"), (webcam, "train")])
    assert full["split"].iloc[: len(base)].tolist() == base["split"].tolist()
    extra = full.iloc[len(base) :]
    assert set(extra.loc[extra["fg_class"] == "human", "split"]) == {"train", "val", "test"}
    assert (full.iloc[-10:]["split"] == "train").all()  # webcam frames: training only
    assert full.loc[full["fg_class"] == "human", "label"].eq(6).all()


def test_extra_rows_from_known_cameras_keep_that_cameras_split() -> None:
    from farmguard.data.dataset import build_manifest

    cfg = load_config(PROJECT_ROOT / "configs" / "res112_human.yaml")
    cfg["data"]["min_per_class_eval"] = 0
    rng = np.random.default_rng(2)
    lila = pd.DataFrame(
        {
            "fg_class": rng.choice(["elephant", "deer_antelope", "empty"], 300),
            "group": [f"SWG/loc{i}" for i in rng.integers(0, 30, 300)],
            "ok": True,
            "is_gray": False,
        }
    )
    known = sorted(set(lila["group"]))[:10]
    deer = pd.DataFrame(
        {
            "fg_class": "deer_antelope",
            "group": known + [f"Idaho/{i}" for i in range(40)],
            "ok": True,
            "is_gray": False,
        }
    )
    base, _ = build_manifest(lila, cfg)
    full, problems = build_manifest(lila, cfg, [(deer, "auto")])
    assert full["split"].iloc[: len(base)].tolist() == base["split"].tolist()
    assert not [p for p in problems if "more than one split" in p]
    split_of = dict(zip(base["group"], base["split"], strict=False))
    extra = full.iloc[len(base) :]
    for g, s in zip(extra["group"], extra["split"], strict=True):
        if g in split_of:
            assert s == split_of[g]
    assert set(extra.loc[extra["group"].str.startswith("Idaho"), "split"]) == {
        "train",
        "val",
        "test",
    }


def test_train_caps_trim_only_train_rows() -> None:
    from farmguard.data.dataset import build_manifest

    cfg = load_config(PROJECT_ROOT / "configs" / "res112_human.yaml")
    cfg["data"]["min_per_class_eval"] = 0
    n = 600
    rng = np.random.default_rng(3)
    lila = pd.DataFrame(
        {
            "fg_class": "deer_antelope",
            "common_name": rng.choice(["blue wildebeest", "impala"], n),
            "group": [f"loc{i}" for i in rng.integers(0, 60, n)],
            "hash": rng.integers(0, 2**62, n),
            "ok": True,
            "is_gray": False,
        }
    )
    base, _ = build_manifest(lila, cfg)
    cfg["data"]["train_caps"] = {"blue wildebeest": 50}
    capped, _ = build_manifest(lila, cfg)
    wb = capped["common_name"] == "blue wildebeest"
    assert (wb & (capped["split"] == "train")).sum() == 50
    for s in ("val", "test"):
        assert (capped["split"] == s).sum() == (base["split"] == s).sum()
    assert ((~wb) & (capped["split"] == "train")).sum() == (
        (base["common_name"] != "blue wildebeest") & (base["split"] == "train")
    ).sum()


def test_composite_puts_photo_on_phone_inside_background() -> None:
    from farmguard.data.composite import compose

    bg = Image.new("L", (256, 192), 128)
    photo = Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (192, 1)))  # a gradient
    a = compose(bg, photo, np.random.default_rng(7))
    b = compose(bg, photo, np.random.default_rng(7))
    assert a.size == (256, 192) and a.mode == "L"
    assert np.array_equal(np.asarray(a), np.asarray(b))  # seeded => reproducible
    arr = np.asarray(a, dtype=np.float32)
    # The flat background gained a screen: the centre now varies, unlike the plain gray.
    assert arr[60:130, 100:156].std() > 10  # background noise std is at most 6


def test_main_keep_classes_filters_lila_after_split() -> None:
    from farmguard.data.dataset import build_manifest

    cfg = load_config(PROJECT_ROOT / "configs" / "res112_clear.yaml")
    cfg["data"]["min_per_class_eval"] = 0
    rng = np.random.default_rng(5)
    lila = pd.DataFrame(
        {
            "fg_class": rng.choice(["elephant", "empty", "wild_boar"], 400),
            "group": [f"loc{i}" for i in rng.integers(0, 40, 400)],
            "image_key": [f"k{i}" for i in range(400)],
            "ok": True,
            "is_gray": False,
        }
    )
    cfg["data"]["main_keep_classes"] = []
    full, _ = build_manifest(lila, cfg)
    cfg["data"]["main_keep_classes"] = ["empty"]
    kept, _ = build_manifest(lila, cfg)
    assert set(kept["fg_class"]) == {"empty"}
    split_before = dict(zip(full["image_key"], full["split"], strict=True))
    assert all(split_before[k] == s for k, s in zip(kept["image_key"], kept["split"], strict=True))


def test_night_augmentation_darkens_bright_frames() -> None:
    from farmguard.data.dataset import build_augmenter

    aug_cfg = {
        "flip": False,
        "zoom": 0.0,
        "translate": 0.0,
        "brightness": 0.0,
        "contrast": 0.0,
        "noise_std": 0.0,
        "gamma_range": [1.0, 1.0],
        "night": {
            "p": 1.0,
            "darken": [0.2, 0.3],
            "noise_std": 5.0,
            "blur_p": 1.0,
            "falloff": [0.5, 0.5],
        },
    }
    x = np.full((4, 32, 32, 1), 200.0, np.float32)
    out = np.asarray(build_augmenter(aug_cfg, 32, seed=1)(x))
    assert out.shape == x.shape
    assert out.mean() < 80  # 200 * <=0.3, minus the flash falloff
    assert out[:, 16, 16].mean() > out[:, 0, 0].mean()  # centre brighter than the corner


def test_night_flag_uses_local_hour_with_mixed_timezones() -> None:
    df = pd.DataFrame(
        {"datetime": ["2024-05-01T22:10:00+05:30", "2023-01-02T09:00:00-08:00", "", None]}
    )
    assert add_night_flag(df, (19, 6)).tolist() == [True, False, False, False]


def test_class_aliases_rename_before_labelling() -> None:
    from farmguard.data.dataset import build_manifest

    cfg = load_config(PROJECT_ROOT / "configs" / "res112_clear.yaml")
    cfg["data"]["min_per_class_eval"] = 0
    cfg["data"]["main_keep_classes"] = ["elephant", "deer_antelope", "empty"]
    cfg["data"]["class_aliases"] = {"deer_antelope": "deer"}
    rng = np.random.default_rng(6)
    lila = pd.DataFrame(
        {
            "fg_class": rng.choice(["elephant", "deer_antelope", "empty", "primate"], 200),
            "group": [f"loc{i}" for i in rng.integers(0, 20, 200)],
            "ok": True,
            "is_gray": False,
        }
    )
    m, _ = build_manifest(lila, cfg)
    assert set(m["fg_class"]) == {"elephant", "deer", "empty"}
    assert m.loc[m["fg_class"] == "deer", "label"].eq(1).all()


def test_extra_split_does_not_depend_on_modelled_classes() -> None:
    from farmguard.data.dataset import build_manifest

    rng = np.random.default_rng(8)
    lila = pd.DataFrame(
        {
            "fg_class": rng.choice(["elephant", "deer_antelope", "empty", "primate"], 300),
            "group": [f"SWG/{i}" for i in rng.integers(0, 30, 300)],
            "image_key": [f"l{i}" for i in range(300)],
            "ok": True,
            "is_gray": False,
        }
    )
    extra = pd.DataFrame(
        {
            "fg_class": rng.choice(["deer_antelope", "other_animal", "empty"], 300),
            "group": [f"Idaho/{i}" for i in rng.integers(0, 40, 300)],
            "image_key": [f"e{i}" for i in range(300)],
            "ok": True,
            "is_gray": False,
        }
    )
    seven = load_config(PROJECT_ROOT / "configs" / "res112_human.yaml")
    four = load_config(PROJECT_ROOT / "configs" / "res112_clear.yaml")
    four["data"]["main_keep_classes"] = ["elephant", "deer_antelope", "empty"]
    four["data"]["class_aliases"] = {"deer_antelope": "deer"}
    for c in (seven, four):
        c["data"]["min_per_class_eval"] = 0
    a, _ = build_manifest(lila, seven, [(extra, "auto")])
    b, _ = build_manifest(lila, four, [(extra, "auto")])
    split_a = dict(zip(a["image_key"], a["split"], strict=True))
    assert all(split_a[k] == s for k, s in zip(b["image_key"], b["split"], strict=True))
