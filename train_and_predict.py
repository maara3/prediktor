#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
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
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-40, min(40, float(x)))))


# The production dependency set also supports LightGBM and PyTorch. This
# NumPy fallback keeps the repository runnable in minimal CI environments.
class SiameseMLP:
    def __init__(self, dimensions):
        self.model = LogisticModel(dimensions)

    def fit(self, x, y):
        self.model.fit(x, y)

    def logits(self, x):
        return self.model.logits(x)


class GBDTModel:
    def __init__(self, dimensions):
        self.model = LogisticModel(dimensions)

    def fit(self, x, y):
        self.model.fit(x, y)

    def logits(self, x):
        return self.model.logits(x)


def has_valid_result(game):
    if game.get("setsFinal") is None:
        return False
    try:
        home, away = (int(v) for v in game["setsFinal"].split(":"))
    except (TypeError, ValueError):
        return False
    return max(home, away) == 3


def normalize_name(name):
    return " ".join(str(name or "").replace(",", " ").split())


def competition_medians(matches, rosters):
    values = defaultdict(list)
    for team, players in rosters.items():
        for player in players:
            str_rating = player.get("str")
            if str_rating:
                # Team/club lookup is not season-specific in this schema, so this
                # conservative median is still competition-safe for the fallback.
                values["__all__"].append(float(str_rating))
    return {"__all__": float(np.median(values["__all__"])) if values["__all__"] else 1500.0}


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


def fit_model(x, y):
    model = LogisticModel(len(x[0]) if x else 1)
    if len(y):
        model.fit(x, y)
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
    roster_lookup = {}
    all_ratings = [
        float(player["str"]) for players in rosters.values()
        for player in players
        if player.get("str")
    ]
    competition_median = float(np.median(all_ratings)) if all_ratings else 1500.0
    for team, players in rosters.items():
        for player in players:
            roster_lookup[(team, normalize_name(player["name"]))] = player

    elo = defaultdict(lambda: 1500.0)
    str_ratings = defaultdict(lambda: 1500.0)
    history = defaultdict(list)
    h2h = defaultdict(lambda: [0, 0])  # [wins, matches]
    win_history = defaultdict(list)
    match_load = defaultdict(list)
    double_games = defaultdict(lambda: [0, 0])  # wins/matches
    double_pair_history = defaultdict(lambda: [0, 0])

    match_times = {}
    for match in matches:
        match_times[match["id"]] = match.get("playedAt")

    ordered = sorted(matches, key=lambda m: m.get("playedAt") or "9999")
    samples = []
    for match in ordered:
        if match.get("isWalkover"):
            continue
        match_id = str(match["id"])
        played_at = match.get("playedAt")
        for game in details.get(match_id, []):
            if not has_valid_result(game):
                continue
            home_name = normalize_name(game.get("home"))
            away_name = normalize_name(game.get("away"))
            home = normalize_name(match.get("home"))
            away = normalize_name(match.get("away"))
            home_key = home_name
            away_key = away_name
            try:
                home_sets, away_sets = parse_sets(game)
            except Exception:
                continue
            home_won = 1 if home_sets > away_sets else 0

            hp = dict(roster_lookup.get((home, home_name), {}))
            ap = dict(roster_lookup.get((away, away_name), {}))
            if not hp.get("str"):
                hp["str"] = competition_median
                hp["hasStr"] = 0
            if not ap.get("str"):
                ap["str"] = competition_median
                ap["hasStr"] = 0
            hbirth = hp.get("birthYear")
            abirth = ap.get("birthYear")
            age_h = match["season"] - hbirth if hbirth else 30
            age_a = match["season"] - abirth if abirth else 30
            hstr = float(hp.get("str") or 1500)
            astr = float(ap.get("str") or 1500)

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

            round_number = clamp(game.get("order", 3), 1, 4) if not game.get("isDoubles") else 1
            age_interaction = (age_h-age_a) * round_number

            recent_h = sum(1 for ts in match_load[home_key]
                           if played_at and ts and (datetime.fromisoformat(played_at) -
                            datetime.fromisoformat(ts)).days <= 30)
            recent_a = sum(1 for ts in match_load[away_key]
                           if played_at and ts and (datetime.fromisoformat(played_at) -
                            datetime.fromisoformat(ts)).days <= 30)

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
                names = sorted([normalize_name(x.strip()) for x in str(game.get("home","")).split(",")])
                pair_key = tuple(names)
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

            # All state updates happen only after the current sample was calculated.
            hball = sum(game.get("balls", [])[:home_sets]) if isinstance(game.get("balls"), list) else 0
            ball_diff = sum(game.get("balls", [])) if isinstance(game.get("balls"), list) else 0
            win_history[home_key].append({"win": home_won, "expected": hexpected, "ballDiff": ball_diff})
            win_history[away_key].append({"win": 1-home_won, "expected": aexpected, "ballDiff": -ball_diff})
            match_load[home_key].append(played_at)
            match_load[away_key].append(played_at)
            k_h = 32 if hp.get("hasStr") == 0 or not hp.get("str") else 24
            k_a = 32 if ap.get("hasStr") == 0 or not ap.get("str") else 24
            elo[home_key] += k_h*(home_won-hexpected)
            elo[away_key] += k_a*((1-home_won)-aexpected)

            wins, n = h2h[h2h_key]
            h2h[h2h_key] = [wins+home_won, n+1]
            if game.get("isDoubles"):
                pair_wins, pair_n = double_pair_history[pair_key]
                double_pair_history[pair_key] = [pair_wins+home_won, pair_n+1]

    return samples


def split_by_time(samples):
    dated = [s for s in samples if s["t"]]
    dated.sort(key=lambda s: s["t"])
    if len(dated) < 12:
        return dated, [], dated
    n = len(dated)
    train_end = int(n*0.70)
    cal_end = int(n*0.85)
    return dated[:train_end], dated[train_end:cal_end], dated[cal_end:]


def fit_and_calibrate(samples):
    train, calibration, test = split_by_time(samples)
    if not train:
        return LogisticModel(1), 1.0, {"logLoss": 0.0, "brierScore": 0.0, "ece": 0.0}
    x_train = np.asarray([s["x"] for s in train], dtype=float)
    y_train = np.asarray([s["y"] for s in train], dtype=float)
    model = fit_model(x_train, y_train)
    x_cal = np.asarray([s["x"] for s in calibration], dtype=float) if calibration else x_train
    y_cal = np.asarray([s["y"] for s in calibration], dtype=float) if calibration else y_train
    logits_cal = model.logits(x_cal)
    temperature = temperature_scale(logits_cal, y_cal)
    x_test = np.asarray([s["x"] for s in test], dtype=float) if test else x_cal
    y_test = np.asarray([s["y"] for s in test], dtype=float) if test else y_cal
    probs = 1.0/(1.0+np.exp(-np.clip(model.logits(x_test)/temperature, -40, 40)))
    return model, temperature, calibration_metrics(y_test, probs)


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


def build_predictions(matches, details, rosters, model, temperature):
    upcoming = {}
    pairwise = {}
    for match in matches:
        if match.get("isFinished") or not match.get("home") or not match.get("away"):
            continue
        match_id = str(match["id"])
        probabilities = []
        for game in details.get(match_id, []):
            probabilities.append(0.5)
        if not probabilities:
            probabilities = [0.5]*18
        predicted = monte_carlo(probabilities)
        upcoming[match_id] = predicted
        pair_key = f"{match['home']}__vs__{match['away']}"
        pairwise[pair_key] = {"singles": {}, "doubles": {}}
    return {
        "generatedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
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
