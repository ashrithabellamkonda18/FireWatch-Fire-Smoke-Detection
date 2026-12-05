"""Incident history helpers."""
from datetime import datetime

import pandas as pd


def new_entry(source, name, summary, ms, note=""):
    top = max(summary.get("max_fire_conf", 0.0), summary.get("max_smoke_conf", 0.0))
    return {
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Source": source,
        "File": name,
        "Status": summary["status"].upper(),
        "Fire": summary["fire_count"],
        "Smoke": summary["smoke_count"],
        "Top confidence (%)": round(top * 100, 1),
        "Inference (ms)": round(float(ms), 1),
        "Note": note,
    }


def to_dataframe(history):
    return pd.DataFrame(history)