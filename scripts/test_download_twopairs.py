import tempfile
import unittest
from pathlib import Path

from download_twopairs import split_filenames
from kandinsky_dataset import load_images_and_labels, validate_dataset_dir


class DownloadTwoPairsTests(unittest.TestCase):
    def test_split_is_deterministic_disjoint_and_complete(self):
        names = [Path(f"{index:06d}.png") for index in range(20)]
        first = split_filenames(names, seed=42, train_count=12, val_count=4)
        second = split_filenames(reversed(names), seed=42, train_count=12, val_count=4)
        self.assertEqual(first, second)
        flattened = [path for split in first.values() for path in split]
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertEqual(set(flattened), set(names))

    def test_external_loader_uses_expected_layout(self):
        with tempfile.TemporaryDirectory() as temp_name:
            root = Path(temp_name)
            for split in ("train", "val", "test"):
                for label in ("true", "false"):
                    folder = root / split / label
                    folder.mkdir(parents=True)
                    (folder / "000000.png").write_bytes(b"not decoded by this test")
            self.assertEqual(validate_dataset_dir(root), root.resolve())
            paths, labels = load_images_and_labels(root, "train")
            self.assertEqual(labels, [1, 0])
            self.assertEqual(len(paths), 2)


if __name__ == "__main__":
    unittest.main()
