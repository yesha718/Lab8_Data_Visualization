"""
Activity 8 - Section IV: Data and Observation (Items 1 to 20)
Run this script to generate and screenshot each observation plot cleanly.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

STUDENT_NAME = "Your Name"
STUDENT_ID = "202512345"

_id_digits = "".join(ch for ch in str(STUDENT_ID) if ch.isdigit())
_id_num = int(_id_digits[-6:]) if _id_digits else 123456
color1 = f"#{((_id_num * 7) % 256):02x}{((_id_num * 3) % 256):02x}{((_id_num * 5) % 256):02x}"
color2 = f"#{((_id_num * 2) % 256):02x}{((_id_num * 9) % 256):02x}{((_id_num * 4) % 256):02x}"

# Load dataset (auto-checks local or Activity 7 path)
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
    df["release_year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year.fillna(2020).astype(int)
elif "year" in df.columns:
    df["release_year"] = pd.to_numeric(df["year"], errors="coerce").fillna(2020).astype(int)
else:
    df["release_year"] = 2020
df["decade"] = (df["release_year"] // 10) * 10
df["artist"] = df.get("artist", pd.Series(["Unknown"] * len(df))).astype(str).str.strip()
df["track_name"] = df.get("track_name", pd.Series([f"Track_{i}" for i in range(len(df))])).astype(str).str.strip()
df["album"] = df.get("album", pd.Series(["Album"] * len(df))).astype(str).str.strip()

# Run items 1..20 sequentially
for idx in range(1, 21):
    plt.figure(figsize=(8, 5))
    if idx == 1:
        df["duration_min"].plot(kind="hist", bins=30, color=color1, alpha=0.7)
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nHistogram of Song Duration")
        plt.xlabel("Duration (min)")
        plt.ylabel("Frequency")
    elif idx == 2:
        sns.boxplot(x="decade", y="popularity", data=df, palette="coolwarm")
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nBoxplot of Popularity by Decade")
    elif idx == 3:
        sns.countplot(y="artist", data=df, order=df["artist"].value_counts().iloc[:10].index, palette="viridis")
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nTop 10 Artists by Song Count")
    elif idx == 4:
        sns.violinplot(data=df, x="duration_min", y="decade", palette="coolwarm", scale="width", orient="h")
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nRidge Style Plot by Decade")
    elif idx == 5:
        df.groupby("decade")["popularity"].mean().plot(kind="line", color=color1, marker="o")
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nAverage Popularity per Decade")
        plt.xlabel("Decade")
        plt.ylabel("Average Popularity")
    elif idx == 6:
        df["release_year"].value_counts().sort_index().plot(kind="area", color=color2, alpha=0.7)
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nNumber of Songs Over Time")
        plt.xlabel("Year")
        plt.ylabel("Count")
    elif idx == 7:
        plt.close()
        g = sns.FacetGrid(df, col="decade", col_wrap=4, height=3)
        g.map_dataframe(sns.scatterplot, x="duration_min", y="popularity", color=color1)
        g.fig.suptitle(f"{STUDENT_NAME} ({STUDENT_ID})\nPopularity vs Duration per Decade", y=1.02)
        plt.show()
        continue
    elif idx == 8:
        longest = df.nlargest(10, "duration_min")
        plt.stem(longest["track_name"], longest["duration_min"])
        plt.xticks(rotation=90)
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nTop 10 Longest Songs")
    elif idx == 9:
        avg_dur = df.groupby("artist")["duration_min"].mean().nlargest(6)
        plt.plot(avg_dur.values, avg_dur.index, "o", color=color2)
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nAverage Duration: Top 6 Artists")
        plt.xlabel("Duration (min)")
    elif idx == 10:
        ct = pd.crosstab(df["decade"], df["artist"])
        top5 = df["artist"].value_counts().head(5).index
        ct[top5].plot(kind="bar", stacked=True, colormap="coolwarm", ax=plt.gca())
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nTop 5 Artists by Decade")
        plt.ylabel("Number of Songs")
    elif idx == 11:
        top_tracks = df.nlargest(10, "popularity")
        plt.barh(top_tracks["track_name"], top_tracks["popularity"], color=color1)
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nTop 10 Tracks by Popularity")
        plt.gca().invert_yaxis()
    elif idx == 12:
        top_artists = df["artist"].value_counts().head(5).index
        sns.stripplot(data=df[df["artist"].isin(top_artists)], x="artist", y="duration_min", palette="Set2")
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nDuration of Top Artists")
    elif idx == 13:
        top_albums = df["album"].value_counts().head(5)
        plt.pie(top_albums, labels=top_albums.index, autopct="%1.1f%%")
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nTop 5 Albums Distribution")
    elif idx == 14:
        plt.close()
        cg = sns.clustermap(df[["popularity", "duration_min"]].corr(), annot=True, cmap="viridis", figsize=(6, 5))
        cg.fig.suptitle(f"{STUDENT_NAME} ({STUDENT_ID})\nHierarchical Clustering of Features", y=1.02)
        plt.show()
        continue
    elif idx == 15:
        plt.close()
        pp = sns.pairplot(df[["duration_min", "popularity", "release_year"]], diag_kind="kde")
        pp.fig.suptitle(f"{STUDENT_NAME} ({STUDENT_ID})\nPair Plot of Key Attributes", y=1.02)
        plt.show()
        continue
    elif idx == 16:
        df["release_year"].value_counts().sort_index().plot(kind="bar", color=color1)
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nSongs Released per Year")
    elif idx == 17:
        sns.swarmplot(data=df.head(50), x="artist", y="popularity", palette="coolwarm")
        plt.xticks(rotation=45, ha="right")
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nSwarm Plot of Artist Popularity (Sample 50)")
    elif idx == 18:
        plt.hexbin(df["duration_min"], df["popularity"], gridsize=20, cmap="coolwarm", alpha=0.8)
        plt.xlabel("Duration (min)")
        plt.ylabel("Popularity")
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nHexbin Plot of Duration vs Popularity")
        plt.colorbar()
    elif idx == 19:
        sns.ecdfplot(data=df, x="duration_min", color=color1)
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nECDF of Song Duration")
    elif idx == 20:
        top5_a = df["artist"].value_counts().head(5).index
        piv = df.groupby(["decade", "artist"])["popularity"].mean().unstack().fillna(0)
        piv[[c for c in top5_a if c in piv.columns]].plot(kind="bar", ax=plt.gca())
        plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nAverage Popularity by Decade and Top Artists")

    plt.tight_layout()
    plt.show()
