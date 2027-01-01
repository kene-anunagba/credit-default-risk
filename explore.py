"""Step 1: answer the basic portfolio questions with SQL, then chart the main one."""
import re
import sqlite3

import matplotlib.pyplot as plt
import pandas as pd

from common import BLUE, RESULTS, ROOT, load, save

con = sqlite3.connect(":memory:")
load().to_sql("clients", con, index=False)

parts = re.split(r"-- name: (\w+)\n", (ROOT / "queries.sql").read_text())
tables = {}
for name, sql in zip(parts[1::2], parts[2::2]):
    tables[name] = pd.read_sql(sql, con)
    tables[name].to_csv(RESULTS / f"{name}.csv", index=False)
    print(f"\n{name}\n{tables[name].to_string(index=False)}")

t = tables["default_by_repayment_status"]
overall = tables["portfolio_overview"]["default_rate_pct"][0]
fig, ax = plt.subplots(figsize=(8, 4.3))
labels = ["Not late", "1 month late", "2 months late", "3+ months late"]
bars = ax.bar(labels, t["default_rate_pct"], color=BLUE, width=0.6)
for bar, rate, n in zip(bars, t["default_rate_pct"], t["clients"]):
    ax.text(bar.get_x() + bar.get_width() / 2, rate - 1, f"{rate:.0f}%\n{n:,} clients", ha="center", va="top", color="white", fontsize=10)
ax.axhline(overall, color="#52514e", lw=1, ls="--")
ax.text(-0.42, overall + 1.5, f"All clients: {overall:.0f}%", fontsize=10)
ax.set_ylim(0, 90)
ax.set_ylabel("Missed the next payment (%)")
ax.set_title("Being two months late is the clearest warning sign")
ax.grid(axis="x", visible=False)
save(fig, "default_by_repayment_status.png")
