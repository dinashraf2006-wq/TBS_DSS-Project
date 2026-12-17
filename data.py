"""Default data for the TBS Site Selection DSS."""
import numpy as np
import pandas as pd

COMPANY_INFO = {
    "name": "TBS (The Bakery Shop)",
    "problem_title": "Selecting the Best Location for a New Flagship Bakery-Café & Dark Kitchen Hub in Greater Cairo",
    "problem_description": (
        "Evaluate candidate locations for a combined flagship bakery-café and dark kitchen hub "
        "using financial, demand, delivery, demographic, accessibility, and competition criteria."
    ),
}

DEFAULT_ALTERNATIVES = [
    {
        "name": "Site A (New Cairo)",
        "description": "New Cairo – Waterway 1. Established commercial and dining environment with access to nearby residential communities.",
        "opportunity": "Established commercial and dining environment with access to nearby residential communities.",
        "challenge": "Competition from cafés and restaurants, high commercial rent, and existing TBS presence nearby.",
    },
    {
        "name": "Site B (Sheikh Zayed)",
        "description": "Sheikh Zayed – Arkan Plaza. A major dining, retail, and social destination.",
        "opportunity": "Strong walk-in and delivery demand potential from a major lifestyle destination.",
        "challenge": "Strong F&B competition, high rental and operating costs, and possible cannibalization.",
    },
    {
        "name": "Site C (Zamalek)",
        "description": "Zamalek – 26th of July Street. A central, established residential and commercial neighborhood.",
        "opportunity": "Central location with an active residential, commercial, and F&B market.",
        "challenge": "Traffic congestion, limited parking, delivery loading difficulties, and existing TBS presence.",
    },
]

DEFAULT_DECISION_ROWS = [
    {"Criterion":"Annual Rental Cost","Unit":"EGP/year","Type":"Cost","Preliminary Weight (%)":15.0,"Site A (New Cairo)":2700000.0,"Site B (Sheikh Zayed)":4950000.0,"Site C (Zamalek)":1800000.0},
    {"Criterion":"Setup Cost","Unit":"EGP","Type":"Cost","Preliminary Weight (%)":10.0,"Site A (New Cairo)":2300000.0,"Site B (Sheikh Zayed)":2150000.0,"Site C (Zamalek)":2400000.0},
    {"Criterion":"Customer Demand","Unit":"orders/month","Type":"Benefit","Preliminary Weight (%)":20.0,"Site A (New Cairo)":6000.0,"Site B (Sheikh Zayed)":5500.0,"Site C (Zamalek)":4800.0},
    {"Criterion":"Delivery Potential","Unit":"Score (1-10)","Type":"Benefit","Preliminary Weight (%)":15.0,"Site A (New Cairo)":8.0,"Site B (Sheikh Zayed)":9.0,"Site C (Zamalek)":6.0},
    {"Criterion":"Purchasing Power","Unit":"Score (1-10)","Type":"Benefit","Preliminary Weight (%)":15.0,"Site A (New Cairo)":9.0,"Site B (Sheikh Zayed)":8.0,"Site C (Zamalek)":8.0},
    {"Criterion":"Accessibility & Parking","Unit":"Score (1-10)","Type":"Benefit","Preliminary Weight (%)":15.0,"Site A (New Cairo)":8.0,"Site B (Sheikh Zayed)":9.0,"Site C (Zamalek)":5.0},
    {"Criterion":"Competition Level","Unit":"count","Type":"Cost","Preliminary Weight (%)":10.0,"Site A (New Cairo)":8.0,"Site B (Sheikh Zayed)":10.0,"Site C (Zamalek)":12.0},
]

DEFAULT_AHP_MATRIX = np.array([
    [1,2,1/2,1,1,1,2],
    [1/2,1,1/3,1/2,1/2,1/2,1],
    [2,3,1,2,2,2,3],
    [1,2,1/2,1,1,1,2],
    [1,2,1/2,1,1,1,2],
    [1,2,1/2,1,1,1,2],
    [1/2,1,1/3,1/2,1/2,1/2,1],
], dtype=float)

SAATY_RI = {1:0.0, 2:0.0, 3:0.58, 4:0.90, 5:1.12, 6:1.24, 7:1.32, 8:1.41, 9:1.45, 10:1.49}

META_COLS = ["Criterion", "Unit", "Type", "Preliminary Weight (%)"]

def get_default_decision_df():
    return pd.DataFrame(DEFAULT_DECISION_ROWS)
