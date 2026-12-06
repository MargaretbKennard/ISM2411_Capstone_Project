

#ISM2411 Capstone — Shipping & Delivery Analysis
#Author: Margaret Kennard
#Date:   December 6th, 2026


# Business Questions:

#1 Which carrier delivers late most often?
#2 Do late shipments cost more to ship than on-time shipments?
#3 Is there a seasonal pattern in late deliveries?


# AI Disclosure: 
# I used Claude.ai to assist in creating a walkthrough for this project. It helped guide
# my process and thought me how to write certain section of code, particularly when creating
# the graphs. I also submitted my code to the AI for review and feedback to imporove its organization,
# eliminate repetition, and remove unnecessary information. Additionally, I used Clause.ai
# to help determine which research question would be most appropriate and meaningful based on the 
# available dataset.




#------------------------------------------

import os
import pandas as pd
import matplotlib.pyplot as plt


os.makedirs("charts", exist_ok=True)

def save_chart(filename):
    """Tidy layout, save the PNG BEFORE show() (otherwise the PNG is blank)."""
    plt.tight_layout()
    plt.savefig(f"charts/{filename}.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()

#---LOAD---------------------------------------

#make a copy of the raw file 
DATA_FILE = "data/capstone_shipments.csv"
raw = pd.read_csv(DATA_FILE)
df = raw.copy()  # work on a copy so the raw data stays untouched
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())


# --CLEAN------------------------------------

# standardize the column names

df.columns = df.columns.str.lower().str.replace(" ", "_")
print(df.columns.tolist())



# fix the dates
# Compare default parsing vs format="mixed" on the ORIGINAL text in raw

raw_dates = raw["Ship Date"]   # if this gives a KeyError, check raw.columns.tolist()

default_parse = pd.to_datetime(raw_dates, errors="coerce")
mixed_parse = pd.to_datetime(raw_dates, errors="coerce", format="mixed")

print("Unparsed with default parsing:", default_parse.isnull().sum())
print("Unparsed with format='mixed': ", mixed_parse.isnull().sum())



# What's STILL unparsed after the fix?

print(raw_dates[mixed_parse.isnull()].value_counts(dropna=False))

df["ship_date"] = mixed_parse



# Drop rows with an unparseable ship_date (blank, "TBD", "unknown", "pending",
# or impossible dates like 2025-02-30). Without a valid date, a shipment can't be
# placed in time for the seasonal question. Only 43 of 5,000 rows (under 1%).
df = df.dropna(subset=["ship_date"])

#convert the money columns from text to numbers

for col in ["order_value", "freight_cost"]:
    df[col] = df[col].str.replace("$", "", regex=False)
    df[col] = df[col].str.replace(",", "", regex=False)
    df[col] = df[col].astype(float)

df.info()   # both should now say float64



#what to do with negatives

print((df["freight_cost"] < 0).sum(), "negative freight rows")
print(df[df["freight_cost"] < 0].head())

neg = df[df["freight_cost"] < 0]
print(len(neg), "negative rows out of", len(df))
print(neg.head(10))
print(neg["carrier"].value_counts())



# carrier had case, spacing, and one misspelling ("Costal Express");
# normalized so there are exactly 4 carriers

df["carrier"] = (
    df["carrier"]
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
    .str.title()
)
df["carrier"] = df["carrier"].replace({"Costal Express": "Coastal Express"})
print(df["carrier"].value_counts())
print(df["carrier"].nunique())   # should print 4




#handle the blanks 
print(df.isnull().sum())

print(df["warehouse"].value_counts(dropna=False))
print(df["product_category"].value_counts())

# warehouse blank = location not recorded. Filled with "Unknown" so these
# shipments stay available for carrier and cost analysis.
df["warehouse"] = df["warehouse"].fillna("Unknown")

# exact duplicate rows are the same shipment entered twice and would double-count costs
before = len(df)
df = df.drop_duplicates()
print(before - len(df), "duplicates removed")

print(df.describe())

# units = 0 is not a real order, so those rows are removed
df = df[df["units"] > 0]

# units = 9999 is a placeholder value, not a real order size, so those rows are removed
print((df["units"] == 9999).sum(), "rows with units = 9999")
df = df[df["units"] != 9999]
print(df["units"].describe())



# Days late (positive = late); stays NaN where actual_days is missing

df["days_late"] = df["actual_days"] - df["promised_days"]

# Late flag: 1.0 = late, 0.0 = on time, NaN = delivery time not recorded
# (so unrecorded shipments don't get counted as on time)
df["is_late"] = (df["days_late"] > 0).astype(float).where(df["days_late"].notnull())

# Time fields for any seasonal question
df["month"] = df["ship_date"].dt.month
df["quarter"] = df["ship_date"].dt.quarter


# ── BUSINESS QUESTION 1 ──────────────────────────────────────

# Which carrier delivers late most often?
late_by_carrier = (
    df.groupby("carrier")["is_late"].mean().mul(100)
    .sort_values(ascending=False).reset_index()
)
print(late_by_carrier)



plt.figure(figsize=(8, 5))
plt.bar(late_by_carrier["carrier"], late_by_carrier["is_late"], color="steelblue")
plt.title("Late Delivery Rate by Carrier")
plt.xlabel("Carrier")
plt.ylabel("Late Deliveries (%)")
save_chart("q1_late_rate_by_carrier")

# Finding: (write it as numbers with context, e.g., "Carrier X was late
# on Y% of shipments vs. Z% overall.")

#--── BUSINESS QUESTION 2 ──────────────────────────────────────
# Do late shipments cost more to ship than on-time shipments?
valid = df.dropna(subset=["is_late"])
net = valid.groupby("is_late")["freight_cost"].mean()
gross = valid[valid["freight_cost"] >= 0].groupby("is_late")["freight_cost"].mean()

cost_compare = pd.DataFrame({
    "Net (credits included)": net,
    "Gross (credits excluded)": gross,
}).rename(index={0.0: "On Time", 1.0: "Late"})
print(cost_compare)

cost_compare.plot(kind="bar", figsize=(8, 5), rot=0, color=["firebrick", "steelblue"])
plt.title("Average Freight Cost: On-Time vs. Late Shipments")
plt.xlabel("Delivery Status")
plt.ylabel("Average Freight Cost ($)")
save_chart("q2_freight_cost_by_status")

# ── BUSINESS QUESTION 3 ──────────────────────────────────────

# Is there a seasonal pattern in late deliveries?
print("Ship dates:", df["ship_date"].min(), "to", df["ship_date"].max())

late_by_month = (
    df.groupby("month")["is_late"].mean().mul(100).reset_index()
)
print(late_by_month)

plt.figure(figsize=(9, 5))
plt.plot(late_by_month["month"], late_by_month["is_late"],
         marker="o", color="darkorange")
plt.axhline(df["is_late"].mean() * 100, color="gray", linestyle="--",
            label="Overall late rate")
plt.xticks(range(1, 13))
plt.title("Late Delivery Rate by Month")
plt.xlabel("Month")
plt.ylabel("Late Deliveries (%)")
plt.legend()
save_chart("q3_late_rate_by_month")

peak = late_by_month.loc[late_by_month["is_late"].idxmax()]
overall = df["is_late"].mean() * 100
print(f"Q3: month {int(peak['month'])} had the highest late rate at {peak['is_late']:.1f}%, "
      f"vs. {overall:.1f}% overall.")
# Finding: (rewrite the printed sentence here, and guess a business reason
# for the peak, such as holiday volume or weather)

#--FINDINGS------------------------------------

#Q1:
## Finding: Gulf Parcel was late on 38.4% of shipments, 17.7 percentage points above
# the 20.7% overall rate, while Coastal Express was late on only 7.4%.

#Q2:
# Finding: Late shipments averaged $15.94 vs. $68.37 for on-time ones (76.7% lower).

#Q3:
## Finding: November had the highest late rate at 29.1%, 8.4 points above the 20.7%
# overall average. 


#--FINAL CHECK----------------------------------

print("Raw shape:", raw.shape)
print("Clean shape:", df.shape)
df.info()
print(df.isnull().sum())

print(df.describe())

# Checked describe() for impossible values. promised_days (2-5), actual_days (1-11),
# order_value ($54-$11,607) and freight_cost all fall in realistic ranges, so
# nothing else is removed. Negative freight_cost is kept as credits (see above).

#--SAVE CLEAN DATA------------------------------

df.to_csv("data/clean_data.csv", index=False)

#-----------------------------------------------
