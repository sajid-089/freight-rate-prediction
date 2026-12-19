from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data/features/train_features.csv"

WEEKDAYS = {
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday",
}


def show_weekday_stats(df, title):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    if len(df) == 0:
        print("No matching records found.")
        return

    stats = (
        df.groupby("day_of_week")["posted_rate"]
        .agg(["count", "mean", "median", "std"])
        .reindex(range(7))
    )

    stats.index = [WEEKDAYS[i] for i in stats.index]

    print(stats.round(2).to_string())


def main():

    print("=" * 65)
    print("HISTORICAL WEEKDAY PATTERN ANALYSIS")
    print("=" * 65)

    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    # January to September only.
    # October remains separate as our holdout period.
    df = df[
        (df["date"] >= "2025-01-01")
        & (df["date"] < "2025-10-01")
    ].copy()

    # Historical weekday statistics across all routes
    show_weekday_stats(
        df,
        "ALL ROUTES: JANUARY TO SEPTEMBER"
    )

    # Specific December route
    route = df[
        (df["pickup"] == "Lexington")
        & (df["delivery"] == "Fort Wayne")
    ].copy()

    show_weekday_stats(
        route,
        "LEXINGTON TO FORT WAYNE"
    )

    # Specific route and equipment
    route_equipment = route[
        route["equipment"] == "Dry Van"
    ].copy()

    show_weekday_stats(
        route_equipment,
        "LEXINGTON TO FORT WAYNE: DRY VAN"
    )

    print("\nROUTE DATA SUMMARY")
    print("-" * 65)
    print("Total route records:", len(route))
    print("Dry Van records:", len(route_equipment))

    if len(route_equipment) > 0:
        print(
            "Average distance:",
            round(route_equipment["distance"].mean(), 2)
        )

        print(
            "Average weight:",
            round(route_equipment["weight"].mean(), 2)
        )

    print("\nANALYSIS COMPLETED")


if __name__ == "__main__":
    main()