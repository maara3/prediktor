#!/usr/bin/env python3
import argparse
import itertools
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SEASONS = range(2022, 2027)
SVAZY = ["420107", "420707", "420710", "420712", "420810"]
M = 10
LAMBDA = 0.90
ALPHA0 = 1.0


def read_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-40, min(40, float(x)))))


def has_valid_result(game):
    if game.get("setsFinal") is None:
        return False
    try:
        home, away = (int(v) for v in str(game["setsFinal"]).split(":"))
    except (TypeError, ValueError):
        return False
    return max(home, away) == 3 and home != away


def normalize_name(name):
    return " ".join(str(name or "").replace(",", " ").split())


def parse_actor_names(value):
    text = str(value or "").strip()
    parts = [part.strip() for part in re.split(r"\s*,\s*|\s*\+\s*|\s+&\s+|\s+ a\s+", text, flags=re.I) if part.strip()]
    return parts or ([text] if text else [])


def player_identity(match, team, name):
    club = re.sub(r"\s+[A-D]$", "", normalize_name(team))
    return f"{match.get('svazId', '')}|{club}|{normalize_name(name)}"


def parse_datetime(value):
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).replace(tzinfo=None)


def clamp(value, low, high):
    return max(low, min(high, value))


class LogisticModel:
    def __init__(self, dimensions):
        self.w = np.zeros(dimensions)
        self.b = 0.0

    def fit(self, x, y, epochs=500, learning_rate=0.03, l2=0.01):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        for _ in range(epochs):
            logits = x @ self.w + self.b
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
            error = probs - y
            grad_w = x.T @ error / len(y) + l2 * self.w
            grad_b = float(error.mean())
            self.w -= learning_rate * grad_w
            self.b -= learning_rate * grad_b

    def logits(self, x):
        x = np.asarray(x, dtype=float)
        return x @ self.w + self.b


class FittedPredictor:
    def __init__(self, model, means, scales):
        self.model = model
        self.means = means
        self.scales = scales

    def logits(self, x):
        values = np.asarray(x, dtype=float)
        return self.model.logits((values - self.means) / self.scales)


def fit_model(x, y):
    values = np.asarray(x, dtype=float)
    dimensions = values.shape[1] if values.ndim == 2 and values.shape[0] else 1
    model = LogisticModel(dimensions)
    if len(y):
        model.fit(values, y)
    return model


def temperature_scale(logits, y, temperature=1.0):
    logits = np.asarray(logits, dtype=float)
    y = np.asarray(y, dtype=float)
    temperatures = np.linspace(0.25, 5.0, 191)
    best_temperature = temperature
    best_loss = float("inf")
    for candidate in temperatures:
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits / candidate, -40, 40)))
        loss = -np.mean(y * np.log(np.clip(probs, 1e-9, 1-1e-9)) +
                        (1-y) * np.log(np.clip(1-probs, 1e-9, 1-1e-9)))
        if loss < best_loss:
            best_loss = loss
            best_temperature = float(candidate)
    return best_temperature


def calibration_metrics(y, probs):
    y = np.asarray(y)
    probs = np.asarray(probs)
    eps = 1e-9
    log_loss = -np.mean(y*np.log(np.clip(probs, eps, 1-eps)) +
                        (1-y)*np.log(np.clip(1-probs, eps, 1-eps)))
    brier = float(np.mean((probs-y)**2))
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (probs >= low) & (probs < high)
        if mask.any():
            ece += float(mask.mean()) * abs(float(probs[mask].mean()) - float(y[mask].mean()))
    return {"logLoss": float(log_loss), "brierScore": brier, "ece": ece}


def parse_sets(game):
    try:
        home, away = (int(v) for v in game["setsFinal"].split(":"))
    except (TypeError, ValueError):
        return None
    return home, away


def build_features(matches, details, rosters):
    roster_lookup = defaultdict(list)
    for team, players in rosters.items():
        for player in players:
            roster_lookup[(team, normalize_name(player["name"]))].append(player)

    def historical_player(team, name, match):
        try:
            match_season = int(match.get("season"))
        except (TypeError, ValueError):
            return {"str": 1500.0, "hasStr": 0}
        candidates = []
        for player in roster_lookup.get((team, normalize_name(name)), []):
            try:
                roster_season = int(player.get("season"))
            except (TypeError, ValueError):
                continue
            if roster_season < match_season and player.get("svazId") == match.get("svazId"):
                candidates.append((roster_season, player))
        if not candidates:
            return {"str": 1500.0, "hasStr": 0}
        player = max(candidates, key=lambda item: item[0])[1]
        if not player.get("str"):
            return {"str": 1500.0, "hasStr": 0}
        return player

    elo = defaultdict(lambda: 1500.0)
    h2h = defaultdict(lambda: [0, 0])  # [wins, matches]
    win_history = defaultdict(list)
    match_load = defaultdict(list)
    double_pair_history = defaultdict(lambda: [0, 0])

    ordered = sorted(matches, key=lambda m: m.get("playedAt") or "9999")
    samples = []
    for match in ordered:
        if match.get("isWalkover"):
            continue
        match_id = str(match["id"])
        played_at = match.get("playedAt")
        updates = []
        for game in details.get(match_id) or []:
            if not isinstance(game, dict):
                continue
            if not has_valid_result(game):
                continue
            home = normalize_name(match.get("home"))
            away = normalize_name(match.get("away"))
            final_sets = parse_sets(game)
            if final_sets is None:
                continue
            home_sets, away_sets = final_sets
            home_won = 1 if home_sets > away_sets else 0

            home_names = parse_actor_names(game.get("home"))
            away_names = parse_actor_names(game.get("away"))
            if not home_names or not away_names:
                continue
            home_players = []
            away_players = []
            for name in home_names:
                player = dict(historical_player(home, name, match))
                home_players.append((player_identity(match, home, name), player))
            for name in away_names:
                player = dict(historical_player(away, name, match))
                away_players.append((player_identity(match, away, name), player))

            home_key = "+".join(sorted(key for key, _ in home_players))
            away_key = "+".join(sorted(key for key, _ in away_players))
            hstr = float(np.mean([float(player.get("str") or 1500.0) for _, player in home_players]))
            astr = float(np.mean([float(player.get("str") or 1500.0) for _, player in away_players]))
            home_births = [player.get("birthYear") for _, player in home_players if player.get("birthYear")]
            away_births = [player.get("birthYear") for _, player in away_players if player.get("birthYear")]
            try:
                season = int(match.get("season"))
            except (TypeError, ValueError):
                season = 2026
            age_h = season - int(np.mean(home_births)) if home_births else 30
            age_a = season - int(np.mean(away_births)) if away_births else 30

            h2h_key = (home_key, away_key)
            wins, n = h2h[h2h_key]
            ph2h = (wins + ALPHA0) / (n + 2 * ALPHA0)

            hhist = win_history[home_key][-M:]
            ahist = win_history[away_key][-M:]

            def ewma(items):
                if not items:
                    return [0.5, 0.0, 0.0]
                weighted_sum = weighted_residual = weighted_ball_diff = denominator = 0.0
                for reverse_index, item in enumerate(reversed(items)):
                    weight = LAMBDA ** reverse_index
                    weighted_sum += weight * item["win"]
                    weighted_residual += weight * (item["win"] - item["expected"])
                    weighted_ball_diff += weight * item["ballDiff"]
                    denominator += weight
                return [weighted_sum/denominator, weighted_residual/denominator,
                        weighted_ball_diff/denominator]

            hform = ewma(hhist)
            aform = ewma(ahist)
            hexpected = 1 / (1 + 10 ** ((elo[away_key] - elo[home_key])/400))
            aexpected = 1 / (1 + 10 ** ((elo[home_key] - elo[away_key])/400))

            try:
                game_order = int(game.get("order") or 3)
            except (TypeError, ValueError):
                game_order = 3
            round_number = clamp(game_order, 1, 4) if not game.get("isDoubles") else 1
            age_interaction = (age_h-age_a) * round_number

            recent_h = sum(1 for ts in match_load[home_key]
                           if played_at and ts and (parse_datetime(played_at) -
                            parse_datetime(ts)).days <= 30)
            recent_a = sum(1 for ts in match_load[away_key]
                           if played_at and ts and (parse_datetime(played_at) -
                            parse_datetime(ts)).days <= 30)

            feature = [
                elo[home_key]-elo[away_key],
                hstr-astr,
                hform[0]-aform[0],
                hform[1]-aform[1],
                hform[2]-aform[2],
                ph2h-0.5,
                math.log(1+n),
                1.0,
                age_h-age_a,
                age_interaction,
                recent_h-recent_a,
            ]

            if game.get("isDoubles"):
                pair_key = home_key
                pair_wins, pair_n = double_pair_history[pair_key]
                pair_rate = (pair_wins+ALPHA0)/(pair_n+2*ALPHA0)
                feature = feature + [pair_rate, pair_n]
            else:
                feature = feature + [0.5, 0]

            samples.append({
                "t": played_at,
                "isDoubles": bool(game.get("isDoubles")),
                "y": home_won,
                "x": feature
            })

            ball_diff = 0
            updates.append((home_key, away_key, h2h_key, pair_key if game.get("isDoubles") else None,
                            home_won, hexpected, aexpected, ball_diff,
                            all(player.get("hasStr") == 0 for _, player in home_players),
                            all(player.get("hasStr") == 0 for _, player in away_players)))

        # Features for all games in one team match use only strictly earlier matches.
        for home_key, away_key, h2h_key, pair_key, home_won, hexpected, aexpected, ball_diff, missing_h, missing_a in updates:
            k_h = 32 if missing_h else 24
            k_a = 32 if missing_a else 24
            elo[home_key] += k_h*(home_won-hexpected)
            elo[away_key] += k_a*((1-home_won)-aexpected)
            win_history[home_key].append({"win": home_won, "expected": hexpected, "ballDiff": ball_diff})
            win_history[away_key].append({"win": 1-home_won, "expected": aexpected, "ballDiff": -ball_diff})
            match_load[home_key].append(played_at)
            match_load[away_key].append(played_at)
            wins, n = h2h[h2h_key]
            h2h[h2h_key] = [wins + home_won, n + 1]
            if pair_key:
                pair_wins, pair_n = double_pair_history[pair_key]
                double_pair_history[pair_key] = [pair_wins + home_won, pair_n + 1]

    return samples


def split_by_time(samples):
    dated = [s for s in samples if s["t"]]
    dated.sort(key=lambda s: s["t"])
    if len(dated) < 20:
        return dated, [], []
    n = len(dated)
    train_end = int(n*0.70)
    cal_end = int(n*0.85)
    return dated[:train_end], dated[train_end:cal_end], dated[cal_end:]


def fit_and_calibrate(samples):
    train, calibration, test = split_by_time(samples)
    if not train or len({sample["y"] for sample in train}) < 2:
        return None, 1.0, None
    x_train = np.asarray([s["x"] for s in train], dtype=float)
    y_train = np.asarray([s["y"] for s in train], dtype=float)
    means = x_train.mean(axis=0)
    scales = x_train.std(axis=0)
    scales[scales == 0] = 1.0
    x_train = (x_train - means) / scales
    model = fit_model(x_train, y_train)
    predictor = FittedPredictor(model, means, scales)

    temperature = 1.0
    if calibration:
        x_cal = np.asarray([s["x"] for s in calibration], dtype=float)
        y_cal = np.asarray([s["y"] for s in calibration], dtype=float)
        temperature = temperature_scale(predictor.logits(x_cal), y_cal)
    metrics = None
    if test:
        x_test = np.asarray([s["x"] for s in test], dtype=float)
        y_test = np.asarray([s["y"] for s in test], dtype=float)
        probs = 1.0/(1.0+np.exp(-np.clip(predictor.logits(x_test)/temperature, -40, 40)))
        metrics = calibration_metrics(y_test, probs)
    return predictor, temperature, metrics


def monte_carlo(match_probabilities, nsim=10000, fixed_home=0, fixed_away=0,
                stop_at_ten=True, seed=420107):
    rng = np.random.default_rng(seed)
    scores = defaultdict(int)
    home_wins = away_wins = draws = 0
    probabilities = list(match_probabilities)
    for _ in range(nsim):
        home = fixed_home
        away = fixed_away
        for probability in probabilities:
            if (stop_at_ten and (home >= 10 or away >= 10)) or (home + away >= 18):
                break
            if rng.random() < probability:
                home += 1
            else:
                away += 1
            if stop_at_ten and (home >= 10 or away >= 10):
                break
        scores[f"{home}:{away}"] += 1
        if home > away:
            home_wins += 1
        elif away > home:
            away_wins += 1
        else:
            draws += 1
    top_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:10]
    return {
        "homeWinProb": home_wins/nsim,
        "drawProb": draws/nsim,
        "awayWinProb": away_wins/nsim,
        "topScores": [[score, count/nsim] for score, count in top_scores],
    }


def roster_players(team, rosters, season):
    players = list(rosters.get(team, []))
    tagged_players = []
    for player in players:
        try:
            player_season = int(player.get("season"))
        except (TypeError, ValueError):
            continue
        tagged_players.append((player_season, player))
    if tagged_players:
        eligible = [item for item in tagged_players if item[0] <= season]
        selected_season = max(eligible or tagged_players, key=lambda item: item[0])[0]
        players = [player for year, player in tagged_players if year == selected_season]
    else:
        players = list({player.get("name"): player for player in players}.values())

    def player_order(player):
        try:
            return int(player.get("order") or 10**9)
        except (TypeError, ValueError):
            return 10**9
    players.sort(key=player_order)
    ratings = [
        float(player["str"]) for player in players
        if player.get("str") and str(player["str"]).replace(".", "", 1).isdigit()
    ]
    median = float(np.median(ratings)) if ratings else 1500.0
    output = []
    for player in players:
        rating = player.get("str")
        try:
            rating = float(rating) if rating else median
        except (TypeError, ValueError):
            rating = median
        birth_year = player.get("birthYear")
        try:
            age = season - int(birth_year) if birth_year else (
                int(player.get("age")) if player.get("age") else 30
            )
        except (TypeError, ValueError):
            age = 30
        output.append({
            "name": normalize_name(player.get("name")),
            "rating": rating,
            "age": age,
        })
    return [player for player in output if player["name"]]


def game_features(home_players, away_players, round_number, is_doubles):
    home_rating = float(np.mean([player["rating"] for player in home_players]))
    away_rating = float(np.mean([player["rating"] for player in away_players]))
    home_age = float(np.mean([player["age"] for player in home_players]))
    away_age = float(np.mean([player["age"] for player in away_players]))
    age_difference = home_age - away_age
    return [
        home_rating - away_rating,
        home_rating - away_rating,
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        age_difference,
        age_difference * (1 if is_doubles else round_number),
        0.0,
        0.5,
        0.0,
    ]


def predict_game_probability(home_players, away_players, round_number, is_doubles,
                              model, temperature):
    features = game_features(home_players, away_players, round_number, is_doubles)
    if model is None:
        difference = features[0]
        return 1.0 / (1.0 + 10 ** (-difference / 400.0))
    logit = float(model.logits([features])[0]) / temperature
    return sigmoid(logit)


def build_predictions(matches, details, rosters, model, temperature):
    upcoming = {}
    pairwise = {}
    for match in matches:
        if match.get("isFinished") or not match.get("home") or not match.get("away"):
            continue
        match_id = str(match["id"])
        try:
            season = int(match.get("season") or 2026)
        except (TypeError, ValueError):
            season = 2026
        home_players = roster_players(match["home"], rosters, season)
        away_players = roster_players(match["away"], rosters, season)
        if len(home_players) < 4 or len(away_players) < 4:
            continue

        probabilities = [
            predict_game_probability(home_players[:2], away_players[:2], 1,
                                     True, model, temperature),
            predict_game_probability(home_players[2:4], away_players[2:4], 1,
                                     True, model, temperature),
        ]
        for round_number in range(1, 5):
            for player_index in range(4):
                away_index = (player_index + round_number - 1) % 4
                probabilities.append(predict_game_probability(
                    [home_players[player_index]], [away_players[away_index]],
                    round_number, False, model, temperature
                ))

        played = [
            game for game in (details.get(match_id) or [])
            if isinstance(game, dict) and has_valid_result(game)
        ]
        played_results = [parse_sets(game) for game in played]
        fixed_home = sum(result[0] > result[1] for result in played_results if result is not None)
        fixed_away = len(played) - fixed_home
        probabilities = probabilities[min(len(played), len(probabilities)):]
        predicted = monte_carlo(probabilities, fixed_home=fixed_home, fixed_away=fixed_away)
        predicted["method"] = "trained-logistic" if model is not None else "str-rating-baseline"
        predicted["playedGames"] = len(played)
        upcoming[match_id] = predicted
        pair_key = f"{match['home']}__vs__{match['away']}"
        singles = {}
        for home_player in home_players:
            for away_player in away_players:
                singles[f"{home_player['name']}__vs__{away_player['name']}"] = predict_game_probability(
                    [home_player], [away_player], 1, False, model, temperature
                )
        doubles = {}
        for home_pair in itertools.combinations(home_players, 2):
            for away_pair in itertools.combinations(away_players, 2):
                home_key = "+".join(player["name"] for player in home_pair)
                away_key = "+".join(player["name"] for player in away_pair)
                doubles[f"{home_key}__vs__{away_key}"] = predict_game_probability(
                    home_pair, away_pair, 1, True, model, temperature
                )
        pairwise[pair_key] = {"singles": singles, "doubles": doubles}
    return {
        "generatedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "modelStatus": "trained" if model is not None else "insufficient-history",
        "upcomingMatches": upcoming,
        "teamPairwiseMatrices": pairwise,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()

    matches = read_json("matches.json", [])
    details = read_json("details.json", {})
    rosters = read_json("rosters.json", {})
    if args.simulate:
        print(json.dumps(monte_carlo([0.55]*18), ensure_ascii=False))
        return

    samples = build_features(matches, details, rosters)
    model, temperature, metrics = fit_and_calibrate(samples)
    predictions = build_predictions(matches, details, rosters, model, temperature)
    predictions["modelMetrics"] = metrics
    predictions["temperature"] = temperature
    Path("predictions.json").write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
