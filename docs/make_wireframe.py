"""Generates docs/wireframe.png (low-fidelity layout of the proposed dashboard)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
import numpy as np

G, DG, LG, ACC, RED, ORG, GRN = "#9aa5a0", "#3b4a43", "#eef2ef", "#2e7d32", "#d62728", "#f39c12", "#2ca02c"
fig, ax = plt.subplots(figsize=(16, 10))
ax.set_xlim(0, 160); ax.set_ylim(0, 100); ax.axis("off")

def box(x, y, w, h, fc="white", ec=G, lw=1.2, r=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
def txt(x, y, s, size=8, c=DG, w="normal", ha="left", va="center"):
    ax.text(x, y, s, fontsize=size, color=c, fontweight=w, ha=ha, va=va, zorder=5)

# header
box(1, 93, 158, 6, fc=ACC, ec=ACC)
txt(3, 96, "Price Trend Classification & Interactive Alert Dashboard", 12, "white", "bold")
txt(157, 96, "San Francisco Public Market, Agusan del Sur", 8, "white", ha="right")

# sidebar
box(1, 1, 24, 90, fc=LG)
txt(3, 88, "FILTERS", 9, DG, "bold")
items = ["Upload CSV (optional)", "Price measure  [Prevailing v]", "Commodity group  [x][x][x]",
         "Commodities  [multi-select]", "Monitoring dates  |--o======o--|", "", "ANALYSIS SETTINGS",
         "Rising/Falling threshold  +-5%", "Spike alert  +-15%", "Stall price gap  50%", "Min. availability  80%"]
for i, s in enumerate(items):
    y = 82 - i * 6
    if s == "ANALYSIS SETTINGS":
        txt(3, y, s, 9, DG, "bold")
    elif s:
        box(2.5, y - 2, 21, 4, fc="white"); txt(3.5, y, s, 6.2)

# KPI cards
kp = [("Latest monitoring", "Jul 23, 2025", DG), ("Commodities", "40", DG), ("High priority", "2", RED),
      ("Medium priority", "9", ORG), ("Predicted to rise", "4", RED)]
for i, (a, b, c) in enumerate(kp):
    x = 27 + i * 26.4
    box(x, 83, 25, 8); txt(x + 1.5, 88.5, a, 7, G); txt(x + 1.5, 85.2, b, 12, c, "bold")

# tabs
tabs = ["1 Data Exploration", "2 Data Mining", "3 Visualization", "4 Insights", "5 Decision Support", "6 Reporting"]
for i, t in enumerate(tabs):
    x = 27 + i * 22
    box(x, 77, 21, 4.5, fc=(ACC if i == 2 else "white"), ec=ACC)
    txt(x + 10.5, 79.2, t, 7, "white" if i == 2 else ACC, "bold", "center")

# panel A: line chart
box(27, 41, 63, 34); txt(29, 73, "Price trend comparison  (multi-select, Low-High band toggle)", 8, DG, "bold")
xs = np.linspace(31, 87, 8)
for k, (c, base) in enumerate([(ACC, 64), (RED, 56), ("#1f77b4", 60), (ORG, 66)]):
    ys = base + np.cumsum(np.random.RandomState(k).randn(8)) * 1.2
    ax.plot(xs, np.clip(ys - 6, 47, 70), color=c, lw=1.6, marker="o", ms=3)
ax.plot([30, 30, 89], [68, 44, 44], color=G, lw=1)
txt(58, 42.5, "monitoring date", 6, G, ha="center")

# panel B: heatmap
box(92, 41, 67, 34); txt(94, 73, "Week-to-week change heatmap (%)", 8, DG, "bold")
rs = np.random.RandomState(3)
cols = [RED, "#f6a09a", "#e6e6e6", "#a8d8a8", GRN]
for r in range(8):
    txt(94, 69 - r * 3.3, f"Commodity {r+1}", 6, G)
    for c in range(5):
        ax.add_patch(Rectangle((113 + c * 8, 67.4 - r * 3.3), 7.5, 3, fc=cols[rs.randint(0, 5)], ec="white"))
for c in range(5):
    txt(116.7 + c * 8, 43.5, f"Wk {c+1}", 6, G, ha="center")

# panel C: price watch table
box(27, 1, 94, 38); txt(29, 36.5, "Price Watch: priority indicators & recommended actions", 8, DG, "bold")
hdr = ["Priority", "Commodity", "Change", "Predicted", "Alerts", "Office"]
xs_ = [29, 41, 62, 75, 90, 108]
for h, x in zip(hdr, xs_):
    txt(x, 33, h, 7, "white", "bold")
ax.add_patch(Rectangle((28, 31.6), 92, 3, fc=ACC, zorder=3))
rows = [("High", RED, "Chayote", "-33%", "Rising", "Drop, Rising", "MAO, LPCC"),
        ("High", RED, "Squash", "+31%", "Rising", "Spike, Gap", "MAO, Mkt"),
        ("Medium", ORG, "Carrots", "+18%", "Rising", "Spike", "MAO, LPCC"),
        ("Medium", ORG, "Cucumber", "+50%", "Stable", "Spike", "MAO, LPCC"),
        ("Low", "#e0c000", "Pomelo", "-16%", "Falling", "Drop", "MAO"),
        ("Normal", GRN, "Papaya", "+5%", "Stable", "None", "-")]
for i, row in enumerate(rows):
    y = 28.5 - i * 4.2
    ax.add_patch(Rectangle((28, y - 1.8), 92, 4, fc=LG if i % 2 == 0 else "white", ec="none"))
    ax.add_patch(plt.Circle((30, y), 0.9, color=row[1]))
    txt(31.5, y, row[0], 6.5)
    for v, x in zip(row[2:], xs_[1:]):
        txt(x, y, v, 6.5)
txt(29, 3.5, "Action list by office  [MAO] [Market Office] [LPCC]  (expandable)", 7, G)

# panel D: model + report
box(123, 1, 36, 38); txt(125, 36.5, "Data Mining & Reporting", 8, DG, "bold")
box(125, 21, 32, 12, fc=LG); txt(126.5, 31, "Model comparison", 7, DG, "bold")
for i, s in enumerate(["Logistic Regression  acc / F1", "Decision Tree  acc / F1", "Random Forest  acc / F1"]):
    txt(126.5, 28.3 - i * 2.6, s, 6)
box(125, 12, 32, 7, fc=LG); txt(126.5, 17.5, "Confusion matrix + feature importance", 6.3)
box(125, 3, 10, 6, fc=ACC, ec=ACC); txt(130, 6, "HTML", 7, "white", "bold", "center")
box(136, 3, 10, 6, fc=ACC, ec=ACC); txt(141, 6, "Excel", 7, "white", "bold", "center")
box(147, 3, 10, 6, fc=ACC, ec=ACC); txt(152, 6, "CSV", 7, "white", "bold", "center")
txt(1, -1.5, "Illustrative wireframe: all values and charts are placeholders, not actual findings.", 7.5, G)
fig.savefig("docs/wireframe.png", dpi=130, bbox_inches="tight", facecolor="white")
