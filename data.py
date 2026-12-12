"""Default data and domain content for TBS (The Bakery Shop) Site Selection DSS."""

import numpy as np
import pandas as pd

COMPANY_INFO = {
    "name": "TBS (The Bakery Shop)",
    "founded": "2008 (Diplomats Resort, North Coast) by Tarek, Basel, and Sameh",
    "overview": (
        "TBS (The Bakery Shop) is an Egyptian bakery and café brand specializing in freshly "
        "baked products, pastries, sandwiches, desserts, and coffee. The brand serves customers "
        "through both physical branches and online delivery services."
    ),
    "problem_title": (
        "Selecting the Best Location for a New Flagship Bakery-Café & Dark Kitchen Hub in Greater Cairo"
    ),
    "problem_description": (
        "TBS is planning a strategic expansion in Greater Cairo combining two functions in one site: "
        "(1) a Flagship Bakery-Café for walk-in customers, and (2) a Dark Kitchen Hub dedicated to "
        "preparing and dispatching online delivery orders. The decision problem is to evaluate three "
        "candidate locations across financial, demand, delivery, demographic, accessibility, and "
        "competitive criteria."
    ),
}

ALTERNATIVES_INFO = [
    {
        "code": "Site A",
        "name": "New Cairo – Waterway 1",
        "opportunity": "Established commercial and dining environment with access to nearby residential communities.",
        "challenge": "Competition from other cafés/restaurants, high commercial rent, and existing TBS presence nearby.",
    },
    {
        "code": "Site B",
        "name": "Sheikh Zayed – Arkan Plaza",
        "opportunity": "Major dining, retail, and social destination supporting both walk-in and delivery demand.",
        "challenge": "Strong F&B competition, high rental/operating costs, and potential cannibalization with existing Arkan branch.",
    },
    {
        "code": "Site C",
        "name": "Zamalek – 26th of July Street",
        "opportunity": "Central, established residential and commercial neighborhood with active F&B market.",
        "challenge": "Traffic congestion, limited parking, delivery loading difficulties, and existing TBS presence.",
    },
]

CRITERIA_CODES = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]

DEFAULT_DECISION_ROWS = [
    {
        "Criterion": "C1: Annual Rental Cost",
        "Unit": "EGP/year",
        "Type": "Cost",
        "Preliminary Weight (%)": 15.0,
        "Site A (New Cairo)": 2700000.0,
        "Site B (Sheikh Zayed)": 4950000.0,
        "Site C (Zamalek)": 1800000.0,
    },
    {
        "Criterion": "C2: Setup Cost",
        "Unit": "EGP",
        "Type": "Cost",
        "Preliminary Weight (%)": 10.0,
        "Site A (New Cairo)": 2300000.0,
        "Site B (Sheikh Zayed)": 2150000.0,
        "Site C (Zamalek)": 2400000.0,
    },
    {
        "Criterion": "C3: Customer Demand",
        "Unit": "orders/month",
        "Type": "Benefit",
        "Preliminary Weight (%)": 20.0,
        "Site A (New Cairo)": 6000.0,
        "Site B (Sheikh Zayed)": 5500.0,
        "Site C (Zamalek)": 4800.0,
    },
    {
        "Criterion": "C4: Delivery Potential",
        "Unit": "Score (1-10)",
        "Type": "Benefit",
        "Preliminary Weight (%)": 15.0,
        "Site A (New Cairo)": 8.0,
        "Site B (Sheikh Zayed)": 9.0,
        "Site C (Zamalek)": 6.0,
    },
    {
        "Criterion": "C5: Purchasing Power",
        "Unit": "Score (1-10)",
        "Type": "Benefit",
        "Preliminary Weight (%)": 15.0,
        "Site A (New Cairo)": 9.0,
        "Site B (Sheikh Zayed)": 8.0,
        "Site C (Zamalek)": 8.0,
    },
    {
        "Criterion": "C6: Accessibility & Parking",
        "Unit": "Score (1-10)",
        "Type": "Benefit",
        "Preliminary Weight (%)": 15.0,
        "Site A (New Cairo)": 8.0,
        "Site B (Sheikh Zayed)": 9.0,
        "Site C (Zamalek)": 5.0,
    },
    {
        "Criterion": "C7: Competition Level",
        "Unit": "count",
        "Type": "Cost",
        "Preliminary Weight (%)": 10.0,
        "Site A (New Cairo)": 8.0,
        "Site B (Sheikh Zayed)": 10.0,
        "Site C (Zamalek)": 12.0,
    },
]


def get_default_decision_df() -> pd.DataFrame:
    return pd.DataFrame(DEFAULT_DECISION_ROWS)


DEFAULT_AHP_MATRIX = np.array(
    [
        [1.0, 2.0, 1.0 / 2.0, 1.0, 1.0, 1.0, 2.0],
        [1.0 / 2.0, 1.0, 1.0 / 3.0, 1.0 / 2.0, 1.0 / 2.0, 1.0 / 2.0, 1.0],
        [2.0, 3.0, 1.0, 2.0, 2.0, 2.0, 3.0],
        [1.0, 2.0, 1.0 / 2.0, 1.0, 1.0, 1.0, 2.0],
        [1.0, 2.0, 1.0 / 2.0, 1.0, 1.0, 1.0, 2.0],
        [1.0, 2.0, 1.0 / 2.0, 1.0, 1.0, 1.0, 2.0],
        [1.0 / 2.0, 1.0, 1.0 / 3.0, 1.0 / 2.0, 1.0 / 2.0, 1.0 / 2.0, 1.0],
    ],
    dtype=float,
)

SAATY_RI = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
}