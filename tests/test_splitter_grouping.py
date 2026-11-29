"""
tests/test_splitter_grouping.py
---------------------------------
Verify that split_dataset() keeps frames from the same source
sequence entirely within one split (no leakage of near-duplicate
video frames across train/val/test).
"""

import numpy as np
import pytest
from PIL import Image

from data.splitter import extract_group_key, split_dataset


class TestExtractGroupKey:

    def test_groups_sequential_video_frames_together(self):
        """
        The exact pattern from this project's merged dataset:
        DJI_..._MP4-113, -116, -338 etc. should all reduce to the
        same group key despite different frame numbers and hashes.
        """
        names = [
            "DJI_20230914180444_0001_S_MP4-113_jpg.rf.vGzExCqROrRgYJM3D2B0914.jpg",
            "DJI_20230914180444_0001_S_MP4-338_jpg.rf.CQ9DefisEyHDbqS791Ar.jpg",
            "DJI_20230914180444_0001_S_MP4-29_jpg.rf.HhkOe2bbuftguXfM8D02aq.jpg",
        ]
        keys = {extract_group_key(n) for n in names}
        assert len(keys) == 1, f"Expected all frames to share one group key, got {keys}"

    def test_different_videos_get_different_keys(self):
        key1 = extract_group_key("DJI_20230914180444_0001_S_MP4-113_jpg.rf.abc123.jpg")
        key2 = extract_group_key("DJI_20231020093000_0002_S_MP4-45_jpg.rf.def456.jpg")
        assert key1 != key2

    def test_non_matching_filenames_fall_back_to_stem(self):
        """Images without the video-frame pattern get their own unique group."""
        key1 = extract_group_key("bg_frame_001_00.jpg")
        key2 = extract_group_key("bg_frame_002_00.jpg")
        assert key1 != key2
        assert key1 == "bg_frame_001_00"


@pytest.fixture
def video_sequence_dataset_dir(tmp_path):
    """
    Simulate a realistic merged dataset: one large video sequence
    (30 frames) plus several standalone single images -- mirrors the
    actual composition described (one dominant DJI video + other
    sources).
    """
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    def make_image(name):
        arr = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
        Image.fromarray(arr).save(images_dir / f"{name}.jpg")
        (labels_dir / f"{name}.txt").write_text("0 0.5 0.5 0.1 0.1\n")

    # One dominant video sequence: 30 frames
    for i in range(30):
        make_image(f"DJI_20230914180444_0001_S_MP4-{i}_jpg.rf.hash{i:03d}")

    # 10 standalone images from other sources
    for i in range(10):
        make_image(f"standalone_photo_{i}")

    return tmp_path


class TestGroupedSplitDataset:

    def test_video_frames_never_split_across_sets(self, video_sequence_dataset_dir):
        """
        The core regression check: every frame from the same video
        sequence must land in exactly ONE of train/val/test, never
        split across them.
        """
        split_dataset(
            images_dir=str(video_sequence_dataset_dir / "images"),
            labels_dir=str(video_sequence_dataset_dir / "labels"),
            output_dir=str(video_sequence_dataset_dir / "split"),
            val_split=0.2, test_split=0.2, seed=1,
        )

        video_frames_per_split = {}
        for split_name in ("train", "val", "test"):
            img_dir = video_sequence_dataset_dir / "split" / split_name / "images"
            video_frames = [
                p.name for p in img_dir.iterdir()
                if p.name.startswith("DJI_20230914180444_0001_S_MP4")
            ]
            if video_frames:
                video_frames_per_split[split_name] = len(video_frames)

        assert len(video_frames_per_split) == 1, (
            f"Video frames leaked across multiple splits: {video_frames_per_split}. "
            f"All 30 frames from the same source video must land in exactly one split."
        )

    def test_standalone_images_can_still_be_split_individually(self, video_sequence_dataset_dir):
        """Non-video images (each their own group) should still be
        distributable across splits -- grouping shouldn't force
        everything into train."""
        split_dataset(
            images_dir=str(video_sequence_dataset_dir / "images"),
            labels_dir=str(video_sequence_dataset_dir / "labels"),
            output_dir=str(video_sequence_dataset_dir / "split"),
            val_split=0.2, test_split=0.2, seed=1,
        )

        total_standalone = 0
        for split_name in ("train", "val", "test"):
            img_dir = video_sequence_dataset_dir / "split" / split_name / "images"
            total_standalone += sum(
                1 for p in img_dir.iterdir() if p.name.startswith("standalone_photo")
            )
        assert total_standalone == 10

    def test_all_images_accounted_for(self, video_sequence_dataset_dir):
        split_dataset(
            images_dir=str(video_sequence_dataset_dir / "images"),
            labels_dir=str(video_sequence_dataset_dir / "labels"),
            output_dir=str(video_sequence_dataset_dir / "split"),
            val_split=0.2, test_split=0.2, seed=1,
        )
        total = 0
        for split_name in ("train", "val", "test"):
            img_dir = video_sequence_dataset_dir / "split" / split_name / "images"
            total += len(list(img_dir.iterdir()))
        assert total == 40  # 30 video frames + 10 standalone


class TestResplitClearsStaleFiles:
    """
    Regression test for the stale-split bug (July 2026): split_dataset
    copied into existing train/val/test folders without clearing them,
    so files from previous splits accumulated. After several dataset
    merges + re-splits, 142 images sat in BOTH train and test -- the
    model was trained on part of its own test set.
    """

    @staticmethod
    def _make_images(images_dir, names):
        arr = np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)
        for name in names:
            Image.fromarray(arr).save(images_dir / f"{name}.jpg")

    def test_resplit_leaves_no_stale_files_and_no_overlap(self, tmp_path):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir(); labels_dir.mkdir()

        # First dataset state: 10 single-image groups.
        self._make_images(images_dir, [f"vid{i:02d}-1" for i in range(10)])
        split_dataset(str(images_dir), str(labels_dir), str(tmp_path),
                      val_split=0.2, test_split=0.2, seed=1)

        # Dataset changes: half the sources removed, new ones added --
        # exactly what happens when merged data evolves between runs.
        for i in range(5):
            (images_dir / f"vid{i:02d}-1.jpg").unlink()
        self._make_images(images_dir, [f"new{i:02d}-1" for i in range(4)])
        split_dataset(str(images_dir), str(labels_dir), str(tmp_path),
                      val_split=0.2, test_split=0.2, seed=2)

        current = {p.name for p in images_dir.iterdir()}
        seen = set()
        for split in ("train", "val", "test"):
            names = {p.name for p in (tmp_path / split / "images").iterdir()}
            assert not (seen & names), (
                f"{split} overlaps another split: {sorted(seen & names)[:5]}"
            )
            assert names <= current, (
                f"{split} contains stale files not in the current source: "
                f"{sorted(names - current)[:5]}"
            )
            seen |= names
        assert seen == current, "every current source image should be assigned"


class TestRuleBasedPinning:
    """Groups the pin rules select must always land in train,
    regardless of the shuffle seed -- dense-herd flights kept ending up
    in test and dictating the metric."""

    def test_dense_group_never_in_val_or_test(self, tmp_path):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir(); labels_dir.mkdir()

        arr = np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)
        for i in range(8):
            Image.fromarray(arr).save(images_dir / f"herd-{i}.jpg")
        for i in range(12):
            Image.fromarray(arr).save(images_dir / f"solo{i:02d}-1.jpg")

        # 6 boxes on every herd frame -> density 6.0, over the 5.0 rule.
        for i in range(8):
            (labels_dir / f"herd-{i}.txt").write_text(
                "\n".join("0 0.5 0.5 0.05 0.05" for _ in range(6)),
                encoding="utf-8")
        for i in range(12):
            (labels_dir / f"solo{i:02d}-1.txt").write_text(
                "0 0.5 0.5 0.05 0.05", encoding="utf-8")

        for seed in (1, 2, 3):
            split_dataset(str(images_dir), str(labels_dir), str(tmp_path),
                          val_split=0.25, test_split=0.25, seed=seed)
            train = {p.name for p in (tmp_path / "train" / "images").iterdir()}
            for split in ("val", "test"):
                names = {p.name for p in (tmp_path / split / "images").iterdir()}
                assert not any(n.startswith("herd") for n in names), (
                    f"pinned group leaked into {split} with seed {seed}"
                )
            assert sum(n.startswith("herd") for n in train) == 8


class TestVlcsnapGrouping:
    """
    VLC snapshots are named for the wall-clock moment the screenshot
    was taken, not video id + frame index, so the generic rules gave
    every frame its own group. Measured on the real data: 158 files,
    one continuous 4.5-minute capture at a median 1s interval, 62% of
    consecutive pairs near-identical -- one scene that had been leaking
    across train (95) / val (35) / test (28).
    """

    def test_all_snapshots_of_one_capture_share_a_group(self):
        names = [
            "vlcsnap-2022-12-09-11h06m47s608_png.rf.KfImMwjDofi8RWWEhAY8.png",
            "vlcsnap-2022-12-09-11h08m41s023_png.rf.TabcDEF123456789012345.png",
            "vlcsnap-2022-12-09-11h11m14s311_png.rf.VzzzYYY99988877766655.png",
        ]
        keys = {extract_group_key(n) for n in names}
        assert keys == {"vlcsnap-2022-12-09"}, keys

    def test_different_capture_dates_stay_separate(self):
        a = extract_group_key("vlcsnap-2022-12-09-11h06m47s608_png.rf.AAA.png")
        b = extract_group_key("vlcsnap-2023-01-15-09h00m00s000_png.rf.BBB.png")
        assert a != b

    def test_does_not_disturb_dji_grouping(self):
        key = extract_group_key(
            "DJI_20230914180444_0001_S_MP4-113_jpg.rf.vGzExCqROrRgYJM3D2B0914.jpg")
        assert key == "DJI_20230914180444_0001_S_MP4"

    def test_all_vlcsnap_frames_land_in_a_single_split(self, tmp_path):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir(); labels_dir.mkdir()
        arr = np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)
        for i in range(20):
            Image.fromarray(arr).save(
                images_dir / f"vlcsnap-2022-12-09-11h06m{i:02d}s000.png")
        for i in range(12):
            Image.fromarray(arr).save(images_dir / f"other{i:02d}-1.jpg")

        split_dataset(str(images_dir), str(labels_dir), str(tmp_path),
                      val_split=0.25, test_split=0.25, seed=3)

        holding = [s for s in ("train", "val", "test")
                   if any(p.name.startswith("vlcsnap")
                          for p in (tmp_path / s / "images").iterdir())]
        assert len(holding) == 1, (
            f"one recording must not span splits, found in {holding}")


class TestBambiExportGrouping:
    """
    BAMBI's detection frames exported through Roboflow are named
    "<flight>_<frame>" (e.g. "152_14393_jpg.rf.HASH.jpg"). The generic
    rules gave every frame its own group, so one flight's near-identical
    frames would have scattered across train/val/test.
    """

    def test_frames_and_copies_of_one_flight_share_a_group(self):
        names = [
            "152_14393_jpg.rf.333118b6328ba61effb9855b060da05c.jpg",
            "152_14393_jpg.rf.85004f3c188cc968182abe9dd393dea7.jpg",
            "152_14533_jpg.rf.2c5305ca86b4c54f790c585ed5ad19b0.jpg",
            "152_14633.jpg",
        ]
        keys = {extract_group_key(n) for n in names}
        assert keys == {"bambi_flight152"}, keys

    def test_different_flights_stay_separate(self):
        a = extract_group_key("0_7707_jpg.rf.a782601dee3a5cec889f4696784c8c73.jpg")
        b = extract_group_key("10_1980_jpg.rf.90e20db6e3da8c5b2b00124e4a77ffaa.jpg")
        assert (a, b) == ("bambi_flight0", "bambi_flight10")

    def test_does_not_disturb_existing_naming(self):
        assert extract_group_key(
            "DJI_20230914180444_0001_S_MP4-113_jpg.rf.vGzExCqROrRgYJM3D2B0914.jpg"
        ) == "DJI_20230914180444_0001_S_MP4"
        assert extract_group_key("bambi_flight55-000470.jpg") == "bambi_flight55"
        assert extract_group_key(
            "vlcsnap-2022-12-09-11h06m47s608_png.rf.KfImMwjDofi8RWWEhAY8.png"
        ) == "vlcsnap-2022-12-09"

    def test_each_flight_lands_in_a_single_split(self, tmp_path):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir(); labels_dir.mkdir()
        arr = np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)
        frames_per_flight = {142: 15, 46: 10, 31: 8}
        frames_per_flight.update({f: 2 for f in range(200, 212)})
        for flight, n in frames_per_flight.items():
            for i in range(n):
                Image.fromarray(arr).save(
                    images_dir / f"{flight}_{1000 + i}_jpg.rf.h{flight}x{i}.jpg")

        split_dataset(str(images_dir), str(labels_dir), str(tmp_path),
                      val_split=0.25, test_split=0.25, seed=4,
                      max_images_per_group=0)

        for flight in frames_per_flight:
            holding = [s for s in ("train", "val", "test")
                       if any(p.name.startswith(f"{flight}_")
                              for p in (tmp_path / s / "images").iterdir())]
            assert len(holding) == 1, f"flight {flight} spans splits: {holding}"


class TestSplitAppliesClassPolicy:
    """The split bakes the class policy into its labels so the folders
    are self-describing for any external tool."""

    @staticmethod
    def _dataset(tmp_path, label_lines):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir(); labels_dir.mkdir()
        arr = np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)
        for i, lines in enumerate(label_lines):
            Image.fromarray(arr).save(images_dir / f"img{i:03d}-1.jpg")
            if lines is not None:
                (labels_dir / f"img{i:03d}-1.txt").write_text(
                    "\n".join(lines), encoding="utf-8")
        return images_dir, labels_dir

    def _all_split_labels(self, tmp_path):
        out = {}
        for split in ("train", "val", "test"):
            for p in (tmp_path / split / "labels").iterdir():
                out[p.name] = [l for l in p.read_text(encoding="utf-8").splitlines() if l]
        return out

    def test_deer_classes_are_remapped_and_ignored_dropped(self, tmp_path):
        from data.class_policy import ClassPolicy
        images_dir, labels_dir = self._dataset(tmp_path, [
            ["0 0.5 0.5 0.02 0.03"],                        # deer
            ["2 0.4 0.4 0.02 0.03"],                        # roe-deer -> deer
            ["1 0.3 0.3 0.05 0.05"],                        # Person -> dropped
            ["0 0.5 0.5 0.02 0.03", "1 0.1 0.1 0.05 0.05"],  # mixed
            None,                                            # no label file
        ] * 3)
        split_dataset(str(images_dir), str(labels_dir), str(tmp_path),
                      val_split=0.2, test_split=0.2, seed=5,
                      class_policy=ClassPolicy(deer_class_ids=[0, 2],
                                               ignore_class_ids=[1]))

        labels = self._all_split_labels(tmp_path)
        assert len(labels) == 15, "every image must get a label file"
        for name, lines in labels.items():
            for line in lines:
                assert line.split()[0] == "0", f"{name}: non-zero class {line}"

        # 3 copies each of: 1 box, 1 box, 0 boxes, 1 box, 0 boxes
        assert sum(len(v) for v in labels.values()) == 9
        assert sum(1 for v in labels.values() if not v) == 6

    def test_background_images_get_an_empty_file_not_a_missing_one(self, tmp_path):
        from data.class_policy import ClassPolicy
        images_dir, labels_dir = self._dataset(tmp_path, [None] * 6)
        split_dataset(str(images_dir), str(labels_dir), str(tmp_path),
                      val_split=0.2, test_split=0.2, seed=1,
                      class_policy=ClassPolicy())
        for split in ("train", "val", "test"):
            imgs = list((tmp_path / split / "images").iterdir())
            lbls = list((tmp_path / split / "labels").iterdir())
            assert len(imgs) == len(lbls)
            assert all(p.read_text(encoding="utf-8") == "" for p in lbls)

    def test_manifest_records_the_policy(self, tmp_path):
        from data.class_policy import ClassPolicy
        from data.splitter import read_split_manifest, policy_fingerprint
        images_dir, labels_dir = self._dataset(tmp_path, [["0 0.5 0.5 0.1 0.1"]] * 6)
        policy = ClassPolicy(deer_class_ids=[0, 2], ignore_class_ids=[1])
        split_dataset(str(images_dir), str(labels_dir), str(tmp_path),
                      val_split=0.2, test_split=0.2, seed=1, class_policy=policy)
        manifest = read_split_manifest(str(tmp_path))
        assert manifest["class_policy"] == policy_fingerprint(policy)
        assert manifest["class_policy"]["deer_class_ids"] == [0, 2]
