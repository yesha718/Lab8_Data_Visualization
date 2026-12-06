"""
Activity 8 - Appendix E: Additional Exercises (1, 2, and 3)
Designed so you can easily screenshot both the code and the exact output.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

warnings.filterwarnings("ignore")

# Student-specific parameters
student_name = "Your Name"
student_id = "202512345"
color_bar = "teal"
color_line = "darkorange"
cmap_color = "plasma"

for candidate in [
    r"C:\Users\Allen\Documents\Activity 7\spotify_top_1000_tracks.csv",
    "./spotify_dataset/spotify_top_1000_tracks.csv",
    "./spotify_top_1000_tracks.csv",
]:
    if os.path.exists(candidate):
        df = pd.read_csv(candidate, encoding="utf-8", errors="replace")
        break
else:
    raise FileNotFoundError("Place spotify_top_1000_tracks.csv in your working folder.")

if "duration_min" not in df.columns:
    df["duration_min"] = pd.to_numeric(df.get("duration_ms", 210000), errors="coerce") / 60000.0
df["duration_min"] = pd.to_numeric(df["duration_min"], errors="coerce").fillna(3.5)
df["popularity"] = pd.to_numeric(df.get("popularity", 70), errors="coerce").fillna(70.0)
if "release_date" in df.columns:
    df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year.fillna(2020).astype(int)
elif "year" in df.columns:
    df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(2020).astype(int)
else:
    df["year"] = 2020
df["artist"] = df.get("artist", pd.Series(["Unknown"] * len(df))).astype(str).str.strip()
df["track_name"] = df.get("track_name", pd.Series([f"Track_{i}" for i in range(len(df))])).astype(str).str.strip()

# --- EXERCISE 1: Identify Longest Tracks ---
top10_longest = df.sort_values(by="duration_min", ascending=False).head(10)
print("=== Exercise 1: Top 10 Longest Tracks ===")
print(top10_longest[["track_name", "artist", "duration_min"]].to_string(index=False))

plt.figure(figsize=(10, 6))
plt.barh(top10_longest["track_name"], top10_longest["duration_min"], color=color_bar)
plt.gca().invert_yaxis()
plt.xlabel("Duration (minutes)")
plt.ylabel("Track Name")
plt.title(f"{student_name} ({student_id}) - Top 10 Longest Tracks")
plt.tight_layout()
plt.show()

# --- EXERCISE 2: Song Release Trend ---
yearly_counts = df.groupby("year").size().sort_index()
cumulative_counts = yearly_counts.cumsum()

fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.bar(yearly_counts.index, yearly_counts.values, color=color_bar, alpha=0.75, label="Yearly Releases")
ax1.set_xlabel("Year")
ax1.set_ylabel("Songs Released per Year", color=color_bar)

ax2 = ax1.twinx()
ax2.plot(yearly_counts.index, cumulative_counts.values, color=color_line, marker="o", label="Cumulative Total")
ax2.set_ylabel("Cumulative Songs", color=color_line)

plt.title(f"{student_name} ({student_id}) - Song Release Trend & Cumulative Growth")
fig.tight_layout()
plt.show()

# --- EXERCISE 3: Animated Density Map of Duration vs Popularity ---
years_list = sorted(df["year"].unique())
fig, ax = plt.subplots(figsize=(8, 6))

def animate_hex(i):
    ax.clear()
    yr = years_list[i]
    subset = df[df["year"] <= yr]
    ax.hexbin(subset["duration_min"], subset["popularity"], gridsize=20, cmap=cmap_color, mincnt=1)
    ax.set_xlim(df["duration_min"].min() * 0.9, df["duration_min"].max() * 1.05)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Duration (min)")
    ax.set_ylabel("Popularity")
    ax.set_title(f"{student_name} ({student_id}) - Density Map (Year {yr})")

ani3 = FuncAnimation(fig, animate_hex, frames=len(years_list), interval=150, repeat=False)
gif_out = os.path.abspath("exercise3_density_animation.gif")
ani3.save(gif_out, writer=PillowWriter(fps=8))
print(f"Exercise 3 GIF saved at: {gif_out}")
plt.close(fig)
