"""
CodeAlpha Data Analytics Internship - TASK 3: Data Visualization
Datasets: seaborn 'tips' (restaurant sales) and 'flights' (airline passengers)
Run:  python visualization.py
"""
import os
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

tips = sns.load_dataset("tips")
flights = sns.load_dataset("flights")
tips["tip_pct"] = tips["tip"] / tips["total_bill"] * 100
day_order = ["Thur", "Fri", "Sat", "Sun"]

# 1. Bar chart - revenue by day
rev = tips.groupby("day", observed=True)["total_bill"].sum().reindex(day_order)
plt.figure(figsize=(7, 4))
ax = sns.barplot(x=rev.index, y=rev.values)
ax.bar_label(ax.containers[0], fmt="%.0f")
plt.title("Weekend days bring in the most revenue")
plt.ylabel("Total bill ($)")
plt.xlabel("")
plt.tight_layout()
plt.savefig(f"{OUT}/01_revenue_by_day.png", dpi=150)
plt.close()

# 2. Scatter - bill vs tip
plt.figure(figsize=(7, 5))
sns.scatterplot(data=tips, x="total_bill", y="tip", hue="time", size="size", alpha=0.7)
sns.regplot(data=tips, x="total_bill", y="tip", scatter=False, color="black", line_kws={"lw": 1})
plt.title("Bigger bills mean bigger tips")
plt.tight_layout()
plt.savefig(f"{OUT}/02_bill_vs_tip.png", dpi=150)
plt.close()

# 3. Box plot - tip % by day and smoker
plt.figure(figsize=(8, 5))
sns.boxplot(data=tips, x="day", y="tip_pct", hue="smoker", order=day_order)
plt.title("Tip percentage is steady (around 15%) whatever the day")
plt.ylabel("Tip %")
plt.xlabel("")
plt.tight_layout()
plt.savefig(f"{OUT}/03_tip_pct_box.png", dpi=150)
plt.close()

# 4. Line chart - airline passenger trend
plt.figure(figsize=(8, 4))
yearly = flights.groupby("year")["passengers"].sum()
plt.plot(yearly.index, yearly.values, marker="o")
plt.title("Air passengers grew every year from 1949 to 1960")
plt.ylabel("Passengers (thousands)")
plt.tight_layout()
plt.savefig(f"{OUT}/04_passenger_trend.png", dpi=150)
plt.close()

# 5. Heatmap - seasonality
pivot = flights.pivot(index="month", columns="year", values="passengers")
plt.figure(figsize=(10, 5))
sns.heatmap(pivot, cmap="YlOrRd", annot=False)
plt.title("Summer months (Jul-Aug) are the busiest every year")
plt.tight_layout()
plt.savefig(f"{OUT}/05_seasonality_heatmap.png", dpi=150)
plt.close()

# 6. Combined dashboard
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Restaurant & Airline Insights Dashboard", fontsize=16, fontweight="bold")

axes[0, 0].bar(rev.index, rev.values, color=sns.color_palette("deep")[0])
axes[0, 0].set_title("Revenue by day")

sns.scatterplot(data=tips, x="total_bill", y="tip", hue="time", ax=axes[0, 1])
axes[0, 1].set_title("Bill vs tip")

tips.groupby("sex", observed=True)["tip_pct"].mean().plot.pie(
    ax=axes[1, 0], autopct="%.1f%%", ylabel="", title="Average tip % by gender of payer"
)

axes[1, 1].plot(yearly.index, yearly.values, marker="o", color="tab:green")
axes[1, 1].set_title("Passenger growth")

plt.tight_layout()
plt.savefig(f"{OUT}/06_dashboard.png", dpi=150)
plt.close()

print("""
STORY / INSIGHTS
- Saturday and Sunday bring in the most money, so staffing should peak on weekends.
- Tips scale with the bill, and the typical tip is about 15% on every day.
- Air travel grew steadily and peaks in July-August each year, so capacity should be planned for summer.
Charts saved in ./outputs
""")
