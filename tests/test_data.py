import unittest

from src.models.data import FEATURE_COLUMNS, load_features, source_video_id, split_by_video


class VideoGroupingTests(unittest.TestCase):
    def test_chord_and_transition_share_source(self):
        names = ["C_C_01_seg2_pt1.jpg", "N_C_01_seg1_mid.jpg", "C_C_01_seg2.jpg"]
        self.assertEqual({source_video_id(name) for name in names}, {"C_01"})

    def test_distinct_source_videos(self):
        self.assertNotEqual(source_video_id("C_C_01_seg2_pt1.jpg"),
                            source_video_id("C_C_02_seg2_pt1.jpg"))

    def test_invalid_filename_fails(self):
        with self.assertRaises(ValueError):
            source_video_id("unknown.jpg")

    def test_bundled_feature_schema_and_split(self):
        X, y, groups = load_features()
        self.assertEqual(list(X.columns), FEATURE_COLUMNS)
        self.assertEqual(X.shape, (1088, 38))
        self.assertEqual(groups.nunique(), 128)
        train, test = split_by_video(X, y, groups)
        self.assertEqual(len(train) + len(test), len(X))
        self.assertTrue(set(groups.iloc[train]).isdisjoint(groups.iloc[test]))
        self.assertEqual(set(y.iloc[train]), set(y))
        self.assertEqual(set(y.iloc[test]), set(y))


if __name__ == "__main__":
    unittest.main()
