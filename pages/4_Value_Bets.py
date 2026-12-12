from itertools import combinations
from io import BytesIO
import os

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="UFC Edge · Value Bets", page_icon="📈", layout="wide")

st.title("Value Bets")
st.caption("Model-led UFC selections where the estimated probability is higher than the bookmaker market implies. No bet is shown unless the price and model edge both qualify.")

DATA_BASE = "https://raw.githubusercontent.com/Sam-Armstrong/UFC-Almanac/main/data"
ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard"
ODDS_URL = "https://api.the-odds-api.com/v4/sports/mma_mixed_martial_arts/odds/"


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_csv(url):
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return pd.read_csv(BytesIO(response.content))


@st.cache_data(ttl=30 * 60, show_spinner=False)
def load_card():
    response = requests.get(ESPN_URL, timeout=25, headers={"User-Agent": "UFC-Edge/1.0"})
    response.raise_for_status()
    now = pd.Timestamp.now(tz="UTC")
    events = []
    for event in response.json().get("events", []):
        event_date = pd.to_datetime(event.get("date"), utc=True, errors="coerce")
        if pd.isna(event_date) or event_date < now:
            continue
        bouts = []
        for competition in event.get("competitions", []):
            names = []
            for competitor in competition.get("competitors", []):
                athlete = competitor.get("athlete") or {}
                name = athlete.get("displayName") or athlete.get("fullName") or competitor.get("displayName")
                if name:
                    names.append(str(name))
            if len(names) >= 2:
                bouts.append({"Fighter 1": names[0], "Fighter 2": names[1], "Bout": f"{names[0]} vs {names[1]}"})
        if bouts:
            events.append({"name": event.get("name", "Upcoming UFC event"), "date": event_date, "bouts": bouts})
    return sorted(events, key=lambda item: item["date"])


@st.cache_data(ttl=15 * 60, show_spinner=False)
def load_odds(api_key):
    response = requests.get(
        ODDS_URL,
        params={"apiKey": api_key, "regions": "uk", "markets": "h2h,totals", "oddsFormat": "decimal"},
        timeout=25,
    )
    response.raise_for_status()
    return response.json()


def fighter_key(name):
    return " ".join("".join(ch.lower() if ch.isalnum() else " " for ch in str(name)).split())


def build_parlay_candidates(rows, leg_count):
    """Build conservative parlays from qualifying singles, favouring hit probability."""
    candidates = []
    # Parlays are inherently high variance. Require each leg to be a reasonably
    # likely outcome and impose a minimum combined model probability.
    min_leg_probability = 0.60
    min_combined_probability = 0.35 if leg_count == 2 else 0.25
    eligible_rows = [
        row for row in rows
        if float(row["Model probability"]) >= min_leg_probability
    ]
    for legs in combinations(eligible_rows, leg_count):
        if len({leg["Fight"] for leg in legs}) != leg_count:
            continue
        combined_odds = 1.0
        combined_probability = 1.0
        for leg in legs:
            combined_odds *= float(leg["Best odds"])
            combined_probability *= float(leg["Model probability"])
        expected_value = combined_probability * combined_odds - 1
        if combined_probability >= min_combined_probability and expected_value > 0:
            candidates.append({
                "legs": legs,
                "odds": combined_odds,
                "probability": combined_probability,
                "ev": expected_value,
            })
    # Prefer the combination most likely to land, not the biggest theoretical EV.
    return sorted(candidates, key=lambda item: (item["probability"], item["ev"]), reverse=True)


def build_method_of_victory_treble(method_predictions, winner_predictions, method_passed):
    """Pair the predicted winner with the most likely bout method."""
    if not method_passed or method_predictions is None or method_predictions.empty:
        return None

    winner_lookup = {}
    winner_probability_lookup = {}
    for _, winner_row in winner_predictions.iterrows():
        bout = str(winner_row.get("Bout", ""))
        names = bout.split(" vs ", 1)
        predicted_winner = str(winner_row.get("Predicted winner", "")).strip()
        if len(names) == 2 and predicted_winner:
            key = tuple(sorted(fighter_key(name) for name in names))
            winner_lookup[key] = predicted_winner
            probability = pd.to_numeric(winner_row.get(f"{predicted_winner} win %"), errors="coerce")
            if pd.notna(probability):
                winner_probability_lookup[key] = float(probability) / 100

    method_columns = ("KO/TKO %", "Submission %", "Decision %")
    picks = []
    for _, row in method_predictions.iterrows():
        bout = str(row.get("Bout", ""))
        names = bout.split(" vs ", 1)
        if len(names) != 2:
            continue
        key = tuple(sorted(fighter_key(name) for name in names))
        winner = winner_lookup.get(key)
        winner_probability = winner_probability_lookup.get(key)
        if not winner or winner_probability is None:
            continue
        available = {
            column: pd.to_numeric(row.get(column), errors="coerce")
            for column in method_columns
        }
        available = {
            column: float(value) / 100
            for column, value in available.items()
            if pd.notna(value)
        }
        if not available:
            continue
        column, method_probability = max(available.items(), key=lambda item: item[1])
        picks.append({
            "Fight": bout,
            "Fighter": winner,
            "Method": column.removesuffix(" %"),
            "Winner probability": winner_probability,
            "Method probability": method_probability,
            "Joint estimate": winner_probability * method_probability,
        })

    picks.sort(key=lambda pick: pick["Joint estimate"], reverse=True)
    selected, seen_fights = [], set()
    for pick in picks:
        if pick["Fight"] not in seen_fights:
            selected.append(pick)
            seen_fights.add(pick["Fight"])
        if len(selected) == 3:
            break
    if len(selected) != 3:
        return None
    combined_probability = 1.0
    for pick in selected:
        combined_probability *= pick["Joint estimate"]
    return {"legs": selected, "probability": combined_probability}

def render_betting_section(rows, card_name, method_predictions, winner_predictions, method_passed):
    """Render singles and suggested parlays in the main Value Bets page."""
    st.divider()
    st.subheader("Betting selections")
    st.caption(f"Selections for {card_name}. Only picks that pass the model and price filters are shown.")

    if rows:
        singles = sorted(rows, key=lambda item: (item["EV per £1"], item["Edge"]), reverse=True)
        st.markdown("#### Top single bets")
        single_frame = pd.DataFrame(singles[:10]).rename(columns={"Selection": "Pick"})
        single_frame["Model probability"] = (single_frame["Model probability"] * 100).map(lambda x: f"{x:.1f}%")
        single_frame["Market probability"] = (single_frame["Market probability"] * 100).map(lambda x: f"{x:.1f}%")
        single_frame["Edge"] = (single_frame["Edge"] * 100).map(lambda x: f"+{x:.1f} pp")
        single_frame["Best odds"] = single_frame["Best odds"].map(lambda x: f"{x:.2f}")
        single_frame["EV per £1"] = single_frame["EV per £1"].map(lambda x: f"£{x:+.2f}")
        st.dataframe(single_frame, use_container_width=True, hide_index=True)

        st.markdown("#### Higher-probability parlays")
        st.caption("Only combinations with at least 60% model probability on every leg, a minimum combined estimate, and positive estimated value are shown. The highest combined probability ranks first.")
        parlay_columns = st.columns(2)
        for column, leg_count in zip(parlay_columns, (2, 3)):
            with column:
                parlays = build_parlay_candidates(singles, leg_count)
                st.markdown(f"**{leg_count}-leg · higher-probability**")
                if not parlays:
                    st.caption(f"No {leg_count}-leg combination meets the probability and value filters. Better to show no parlay than force one.")
                    continue
                parlay = parlays[0]
                st.metric("Combined odds", f"{parlay['odds']:.2f}")
                for index, leg in enumerate(parlay["legs"], start=1):
                    st.write(f"{index}. **{leg['Selection']}**")
                    st.caption(f"{leg['Fight']} · {leg['Best odds']:.2f} · {leg['Bookmaker']}")
                st.caption(
                    f"Estimated chance {parlay['probability'] * 100:.1f}% · "
                    f"Model EV £{parlay['ev']:+.2f} per £1"
                )
        st.caption("Parlay probabilities multiply leg probabilities and assume independent fight outcomes. This is an approximation, not a validated joint model. Parlays remain high-risk and the probability thresholds do not make them safe bets.")
    else:
        st.info("No selections currently meet the value rules. The app will not force a bet.")

    st.markdown("#### 3-leg method-of-victory treble")
    method_treble = build_method_of_victory_treble(method_predictions, winner_predictions, method_passed)
    if method_treble:
        for index, leg in enumerate(method_treble["legs"], start=1):
            st.write(f"{index}. **{leg['Fighter']} to win by {leg['Method']}**")
            st.caption(f"{leg['Fight']} · Winner model {leg['Winner probability'] * 100:.1f}% · Method model {leg['Method probability'] * 100:.1f}%")
        st.metric("Combined model estimate", f"{method_treble['probability'] * 100:.1f}%")
        st.caption("Model-only treble. Each leg multiplies separate winner and method probabilities, an independence approximation rather than a directly validated joint probability. The current odds feed does not provide verified method-of-victory prices, so no combined odds or expected value is claimed.")
    elif not method_passed:
        st.caption("Unavailable: the method model has not passed its benchmark checks.")
    else:
        st.caption("Not enough separate bouts have usable method predictions for a treble.")

    st.caption("Research tool only. Model estimates are uncertain. No stake is recommended or placed automatically.")

def best_bet_rows(odds_events, bouts, winner_predictions, aux_predictions, winner_passed, round_metrics):
    prediction_lookup = {}
    for _, row in winner_predictions.iterrows():
        names = str(row.get("Bout", "")).split(" vs ", 1)
        if len(names) == 2:
            prediction_lookup[tuple(sorted((fighter_key(names[0]), fighter_key(names[1]))))] = row

    aux_lookup = {}
    if aux_predictions is not None and not aux_predictions.empty:
        for _, row in aux_predictions.iterrows():
            names = str(row.get("Bout", "")).split(" vs ", 1)
            if len(names) == 2:
                aux_lookup[tuple(sorted((fighter_key(names[0]), fighter_key(names[1]))))] = row

    rows = []
    for event in odds_events:
        home, away = str(event.get("home_team", "")).strip(), str(event.get("away_team", "")).strip()
        if not home or not away:
            continue
        pair = tuple(sorted((fighter_key(home), fighter_key(away))))
        bout_prediction = prediction_lookup.get(pair)
        if bout_prediction is None:
            continue

        if winner_passed and "No historical profile" not in str(bout_prediction.get("Data warning", "")):
            home_col = next((c for c in bout_prediction.index if str(c).endswith(" win %") and fighter_key(str(c)[:-6]) == fighter_key(home)), None)
            away_col = next((c for c in bout_prediction.index if str(c).endswith(" win %") and fighter_key(str(c)[:-6]) == fighter_key(away)), None)
            if home_col and away_col:
                probs = {fighter_key(home): float(bout_prediction[home_col]) / 100, fighter_key(away): float(bout_prediction[away_col]) / 100}
                best_prices, best_books, consensus = {}, {}, []
                for book in event.get("bookmakers", []):
                    prices = {}
                    for market in book.get("markets", []):
                        if market.get("key") == "h2h":
                            for outcome in market.get("outcomes", []):
                                price = pd.to_numeric(outcome.get("price"), errors="coerce")
                                if pd.notna(price) and price > 1:
                                    prices[fighter_key(outcome.get("name", ""))] = float(price)
                    p1, p2 = prices.get(fighter_key(home)), prices.get(fighter_key(away))
                    if p1 and p2:
                        implied = (1 / p1) + (1 / p2)
                        consensus.append(((1 / p1) / implied, (1 / p2) / implied))
                        for fighter, price in ((home, p1), (away, p2)):
                            key = fighter_key(fighter)
                            if price > best_prices.get(key, 0):
                                best_prices[key], best_books[key] = price, book.get("title", "UK bookmaker")
                if consensus:
                    market_probs = {fighter_key(home): sum(x[0] for x in consensus) / len(consensus), fighter_key(away): sum(x[1] for x in consensus) / len(consensus)}
                    for fighter in (home, away):
                        key = fighter_key(fighter)
                        price = best_prices.get(key)
                        if not price:
                            continue
                        probability, market_probability = probs[key], market_probs[key]
                        edge = probability - market_probability
                        ev = probability * (price - 1) - (1 - probability)
                        if edge >= 0.05 and ev > 0:
                            rows.append({"Market": "Moneyline", "Fight": f"{home} vs {away}", "Selection": fighter, "Model probability": probability, "Market probability": market_probability, "Edge": edge, "Best odds": price, "Bookmaker": best_books[key], "EV per £1": ev})

        aux = aux_lookup.get(pair)
        if aux is None:
            continue
        for line in ("1.5", "2.5"):
            if not round_metrics.get(line, {}).get("passed"):
                continue
            col = f"Over {line} %"
            if col not in aux.index:
                continue
            over_probability = float(aux[col]) / 100
            best_prices, best_books, consensus = {}, {}, []
            for book in event.get("bookmakers", []):
                over = under = None
                for market in book.get("markets", []):
                    if market.get("key") != "totals":
                        continue
                    for outcome in market.get("outcomes", []):
                        price = pd.to_numeric(outcome.get("price"), errors="coerce")
                        point = pd.to_numeric(outcome.get("point"), errors="coerce")
                        if pd.isna(price) or pd.isna(point) or abs(float(point) - float(line)) > 0.001 or price <= 1:
                            continue
                        if str(outcome.get("name", "")).lower() == "over":
                            over = float(price)
                        elif str(outcome.get("name", "")).lower() == "under":
                            under = float(price)
                if over and under:
                    total = 1 / over + 1 / under
                    consensus.append(((1 / over) / total, (1 / under) / total))
                    for side, price in (("Over", over), ("Under", under)):
                        if price > best_prices.get(side, 0):
                            best_prices[side], best_books[side] = price, book.get("title", "UK bookmaker")
            if not consensus:
                continue
            market_over = sum(x[0] for x in consensus) / len(consensus)
            for side, probability, market_probability in (("Over", over_probability, market_over), ("Under", 1 - over_probability, 1 - market_over)):
                price = best_prices.get(side)
                if not price:
                    continue
                edge = probability - market_probability
                ev = probability * (price - 1) - (1 - probability)
                if edge >= 0.05 and ev > 0:
                    rows.append({"Market": f"Total rounds {line}", "Fight": f"{home} vs {away}", "Selection": f"{side} {line}", "Model probability": probability, "Market probability": market_probability, "Edge": edge, "Best odds": price, "Bookmaker": best_books[side], "EV per £1": ev})
    return rows


try:
    api_key = st.secrets.get("ODDS_API_KEY", os.getenv("ODDS_API_KEY", ""))
except Exception:
    api_key = os.getenv("ODDS_API_KEY", "")

if not api_key:
    st.warning("Live bookmaker odds are not connected. Add ODDS_API_KEY to Streamlit secrets to activate value comparisons.")
    st.stop()

try:
    with st.spinner("Loading the upcoming card, historical fight data and current UK prices…"):
        cards = load_card()
        if not cards:
            st.info("No upcoming UFC card with published matchups is currently available.")
            st.stop()
        card = cards[0]
        results = load_csv(f"{DATA_BASE}/FightResults.csv")
        stats = load_csv(f"{DATA_BASE}/FightStats.csv")
        import ufc_v4
        model, metrics, snapshot, _ = ufc_v4.train_v4_and_evaluate(results, stats)
        from ufc_v4 import predict_v4_matchups
        winner_predictions = predict_v4_matchups(model, snapshot, card["bouts"])
        from ufc_model import train_method_and_round_models, predict_auxiliary_matchups
        aux_models, aux_metrics, aux_snapshot, _ = train_method_and_round_models(results, stats)
        aux_predictions = predict_auxiliary_matchups(aux_models, aux_snapshot, card["bouts"])
        odds_events = load_odds(api_key)

    st.markdown(f"### {card['name']}")
    st.caption(f"{card['date'].tz_convert('Europe/London').strftime('%A %d %B %Y')} · {len(card['bouts'])} published matchups")

    winner_metrics = metrics.get("v4", {})
    winner_passed = bool(metrics.get("v4_beats_v2_brier") and metrics.get("v4_beats_v2_log_loss"))
    round_metrics = aux_metrics.get("rounds", {})
    st.caption("Winner market: " + ("V4 passed both required benchmark checks." if winner_passed else "Paused because V4 has not passed both required benchmark checks."))
    st.caption("Round totals: only lines whose model passed its own untouched-test benchmark are considered.")

    rows = best_bet_rows(odds_events, card["bouts"], winner_predictions, aux_predictions, winner_passed, round_metrics)
    method_passed = bool(aux_metrics.get("method", {}).get("passed"))
    render_betting_section(rows, card["name"], aux_predictions, winner_predictions, method_passed)
    st.caption("A single qualifies only with at least a 5 percentage-point edge over the no-vig UK bookmaker consensus and positive expected value at the best available price. Maximum 10 singles. Prices are snapshots and can move.")

    st.divider()
    st.subheader("How the value filter works")
    st.markdown("""
    - **Model probability:** V4 for moneyline, or a separately validated round-total model.
    - **Market probability:** average UK bookmaker probability after removing each book's overround.
    - **Best odds:** highest matching price found across connected UK bookmakers.
    - **Qualification:** at least **5 percentage points of model edge** and **positive expected value**.
    - **No forced bets:** if no selection qualifies, the list stays empty.
    """)
    st.warning("Research tool only. Positive model expected value is an estimate, not proof of profitability. No stake is recommended or placed automatically.")
    if st.button("Refresh odds and card", type="primary"):
        load_card.clear()
        load_odds.clear()
        st.rerun()
except Exception as exc:
    st.error(f"Value bets could not be prepared: {exc}")
    st.caption("Check the Odds API key, its MMA market access, and whether the historical UFC data feed is available.")
