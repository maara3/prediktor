import unittest

from train_and_predict import build_features, build_predictions


class PredictionTests(unittest.TestCase):
    def test_features_only_use_prior_team_matches(self):
        matches = [
            {"id": "1", "home": "Sokol Zlin A", "away": "Sokol Kromeriz A",
             "season": 2025, "playedAt": "2025-01-01T10:00:00Z"},
            {"id": "2", "home": "Sokol Zlin A", "away": "Sokol Kromeriz A",
             "season": 2025, "playedAt": "2025-01-08T10:00:00Z"},
        ]
        details = {
            "1": [
                {"home": "Home Player", "away": "Away Player", "setsFinal": "3:1", "order": 1},
                {"home": "Home Player", "away": "Away Player", "setsFinal": "3:0", "order": 2},
            ],
            "2": [
                {"home": "Home Player", "away": "Away Player", "setsFinal": "3:2", "order": 1},
            ],
        }

        samples = build_features(matches, details, {})

        self.assertEqual(len(samples), 3)
        self.assertEqual(samples[0]["x"][0], 0)
        self.assertEqual(samples[1]["x"][0], 0)
        self.assertGreater(samples[2]["x"][0], 0)

    def test_predictions_use_roster_ratings_and_create_pairwise_matrices(self):
        match = {
            "id": "fixture",
            "home": "Sokol Zlin A",
            "away": "Sokol Kromeriz A",
            "season": 2025,
        }
        rosters = {
            match["home"]: [
                {"name": f"Home {index}", "str": 1600, "order": index}
                for index in range(1, 5)
            ],
            match["away"]: [
                {"name": f"Away {index}", "str": 1400, "order": index}
                for index in range(1, 5)
            ],
        }

        predictions = build_predictions([match], {}, rosters, None, 1.0)

        result = predictions["upcomingMatches"]["fixture"]
        self.assertEqual(result["method"], "str-rating-baseline")
        self.assertGreater(result["homeWinProb"], result["awayWinProb"])
        self.assertEqual(result["playedGames"], 0)
        matrix = predictions["teamPairwiseMatrices"]["Sokol Zlin A__vs__Sokol Kromeriz A"]
        self.assertEqual(len(matrix["singles"]), 16)
        self.assertEqual(len(matrix["doubles"]), 36)

    def test_historical_features_do_not_use_current_season_ratings(self):
        matches = [
            {"id": "2025", "home": "Sokol Zlin A", "away": "Sokol Kromeriz A",
             "svazId": "420107", "season": 2025, "playedAt": "2025-01-01"},
            {"id": "2026", "home": "Sokol Zlin A", "away": "Sokol Kromeriz A",
             "svazId": "420107", "season": 2026, "playedAt": "2026-01-01"},
        ]
        details = {
            match_id: [
                {"home": "Home Player", "away": "Away Player", "setsFinal": "3:1"}
            ]
            for match_id in ("2025", "2026")
        }
        rosters = {
            "Sokol Zlin A": [
                {"name": "Home Player", "str": 1700, "season": 2025, "svazId": "420107"}
            ],
            "Sokol Kromeriz A": [
                {"name": "Away Player", "str": 1300, "season": 2025, "svazId": "420107"}
            ],
        }

        samples = build_features(matches, details, rosters)

        self.assertEqual(samples[0]["x"][1], 0)
        self.assertEqual(samples[1]["x"][1], 400)


if __name__ == "__main__":
    unittest.main()
