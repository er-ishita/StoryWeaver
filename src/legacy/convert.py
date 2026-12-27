import json
from pathlib import Path
import pandas as pd

# ---------- Load JSON ----------
DATA = Path(__file__).resolve().parents[2] / 'data'
INPUT_JSON = DATA / 'dataset.json'
OUTPUT_CSV = DATA / 'dataset.csv'

with open(INPUT_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

rows = []

for idx, item in enumerate(data, start=1):

    row = {
        "id": idx,
        "emotion": item.get("e", ""),
        "user_prompt": item.get("u", ""),
        "state_1": item.get("s", [""]*3)[0] if len(item.get("s", [])) > 0 else "",
        "state_2": item.get("s", [""]*3)[1] if len(item.get("s", [])) > 1 else "",
        "state_3": item.get("s", [""]*3)[2] if len(item.get("s", [])) > 2 else "",
        "motif": item.get("m", ""),
        "journey": item.get("j", ""),
        "panel_count": item.get("p", 0),
    }

    # Add panels
    panels = item.get("o", [])
    for i in range(6):
        row[f"panel_{i+1}"] = panels[i] if i < len(panels) else ""

    rows.append(row)

df = pd.DataFrame(rows)

# Save CSV
df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

print(f"Saved {len(df)} stories to {OUTPUT_CSV}")
print(df.head())
