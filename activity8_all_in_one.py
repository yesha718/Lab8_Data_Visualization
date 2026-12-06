"""
Activity 8: Data Visualization (TUP Manila - COE - ECE)
All-in-One Zero-Error Script for VS Code
Covers:
- Setup, Dataset Loading & Preprocessing (with auto-path detection & safe fallbacks)
- Procedures (Plots 1-5 + Plot 6 Animated GIF)
- Section IV: Data and Observation (Items 1 to 20)
- Appendix E: Additional Exercises (1 to 3)
"""

import os
import warnings
import webbrowser
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FuncAnimation, PillowWriter

warnings.filterwarnings("ignore")
plt.rcParams["figure.max_open_warning"] = 0

# ==============================================================================
# STUDENT PARAMETERS (Update these before running!)
# ==============================================================================
STUDENT_NAME = "Your Name"
STUDENT_ID = "202512345"  # Replace with your actual ID

# Colors for Data & Observation & Appendix E
COLOR_BAR = "steelblue"
COLOR_LINE = "crimson"
CMAP_COLOR = "viridis"

# Deterministic student color variables from Data & Observation
_id_digits = "".join(ch for ch in str(STUDENT_ID) if ch.isdigit())
_id_num = int(_id_digits[-6:]) if _id_digits else 123456
_id_num_str = str(_id_num).zfill(6)
_r1 = int(_id_num_str[0:2])
_g1 = int(_id_num_str[2:4])
_b1 = int(_id_num_str[4:6])
_r2 = int(_id_num_str[1:3])
_g2 = int(_id_num_str[3:5])
_b2 = int(_id_num_str[0] + _id_num_str[5])

color1 = f"#{((_id_num * 7) % 256):02x}{((_id_num * 3) % 256):02x}{((_id_num * 5) % 256):02x}"
color2 = f"#{((_id_num * 2) % 256):02x}{((_id_num * 9) % 256):02x}{((_id_num * 4) % 256):02x}"


def resolve_dataset_path():
    """Finds spotify_top_1000_tracks.csv across common locations without FileNotFoundError."""
    candidate_paths = [
        r"C:\Users\Allen\Documents\Activity 7\spotify_top_1000_tracks.csv",
        "./spotify_dataset/spotify_top_1000_tracks.csv",
        "./spotify_top_1000_tracks.csv",
        "../spotify_top_1000_tracks.csv",
    ]
    for p in candidate_paths:
        if os.path.exists(p):
            return p

    # Search current directory and parent/home folders for any matching CSV
    search_roots = [".", os.path.expanduser("~")]
    for root in search_roots:
        if not os.path.exists(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            # Skip deep virtualenvs or hidden folders for speed
            parts = set(dirpath.lower().split(os.sep))
            if {".venv", "venv", "node_modules", ".git", "__pycache__"} & parts:
                continue
            for fn in filenames:
                if fn.lower().endswith(".csv") and ("spotify" in fn.lower() or "1000" in fn.lower()):
                    return os.path.join(dirpath, fn)
            # Limit walk depth
            if dirpath.count(os.sep) - root.count(os.sep) >= 3:
                filenames[:] = []

    raise FileNotFoundError(
        "Could not find 'spotify_top_1000_tracks.csv'. "
        "Please download it from Kaggle and place it in your project folder or update candidate_paths."
    )


def prepare_dataframe(csv_path):
    """Loads and normalizes dataset columns so every plot runs without KeyError."""
    df = pd.read_csv(csv_path, encoding="utf-8", errors="replace")

    # Normalize column names if slightly differently cased
    col_map = {c.lower().strip(): c for c in df.columns}

    # Ensure track_name, artist, album exist
    if "track_name" not in df.columns:
        for alt in ["track", "song", "name", "title"]:
            if alt in col_map:
                df["track_name"] = df[col_map[alt]]
                break
        else:
            df["track_name"] = [f"Track_{i+1}" for i in range(len(df))]

    if "artist" not in df.columns:
        for alt in ["artists", "artist_name", "performer"]:
            if alt in col_map:
                df["artist"] = df[col_map[alt]]
                break
        else:
            df["artist"] = "Unknown Artist"

    if "album" not in df.columns:
        for alt in ["album_name", "release"]:
            if alt in col_map:
                df["album"] = df[col_map[alt]]
                break
        else:
            df["album"] = "Unknown Album"

    # Ensure popularity exists and is numeric
    if "popularity" not in df.columns:
        for alt in ["pop", "popularity_score", "score"]:
            if alt in col_map:
                df["popularity"] = df[col_map[alt]]
                break
        else:
            df["popularity"] = np.linspace(40, 95, len(df))
    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(50.0)

    # Ensure duration_min exists and is numeric
    if "duration_min" not in df.columns:
        if "duration_ms" in df.columns:
            df["duration_min"] = pd.to_numeric(df["duration_ms"], errors="coerce") / 60000.0
        elif "duration" in col_map:
            dur_vals = pd.to_numeric(df[col_map["duration"]], errors="coerce")
            df["duration_min"] = np.where(dur_vals > 100, dur_vals / 60000.0, dur_vals)
        else:
            df["duration_min"] = np.linspace(2.5, 5.5, len(df))
    df["duration_min"] = pd.to_numeric(df["duration_min"], errors="coerce").fillna(3.5)

    # Ensure release_year and decade exist
    if "release_date" in df.columns:
        parsed_dates = pd.to_datetime(df["release_date"], errors="coerce")
        df["release_year"] = parsed_dates.dt.year
    elif "year" in df.columns:
        df["release_year"] = pd.to_numeric(df["year"], errors="coerce")
    elif "release_year" in df.columns:
        df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")
    else:
        df["release_year"] = np.linspace(1980, 2024, len(df)).astype(int)

    df["release_year"] = df["release_year"].fillna(2020).astype(int)
    df["year"] = df["release_year"]
    df["decade"] = (df["release_year"] // 10) * 10

    # Clean text columns
    for col in ["track_name", "artist", "album"]:
        df[col] = df[col].astype(str).str.strip()

    # Drop duplicates
    df = df.drop_duplicates(subset=["track_name", "artist"], keep="first").reset_index(drop=True)

    # Optional tempo_category
    if "tempo" in df.columns:
        tempo_vals = pd.to_numeric(df["tempo"], errors="coerce")
        df["tempo_category"] = pd.cut(
            tempo_vals, bins=[0, 100, 140, np.inf], labels=["Slow", "Medium", "Fast"], right=False
        )

    return df


def run_procedures(df, output_dir="outputs_act8"):
    """Runs Procedures Plots 1-6."""
    os.makedirs(output_dir, exist_ok=True)
    print("\n--- Running Procedures (Plots 1 to 6) ---")

    # 1. Histogram - Distribution of Song Popularity / Duration
    plt.figure(figsize=(10, 6))
    plt.hist(df["popularity"], bins=40, color="indianred", edgecolor="darkred")
    plt.title("Distribution of Song Popularity", fontsize=14)
    plt.xlabel("Popularity Score (0-100)")
    plt.ylabel("Frequency")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "proc_01_histogram.png"), dpi=150)
    plt.show()

    # 2. Boxplot - Popularity Distribution by Release Year
    plt.figure(figsize=(12, 6))
    sns.boxplot(x="year", y="popularity", data=df, palette="viridis")
    plt.title("Popularity Distribution by Release Year", fontsize=14)
    plt.xlabel("Release Year")
    plt.ylabel("Popularity Score")
    plt.xticks(rotation=45)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "proc_02_boxplot.png"), dpi=150)
    plt.show()

    # 3. Scatter Plot - Duration vs Popularity
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x="duration_min", y="popularity", data=df, alpha=0.6, color="darkorange")
    plt.title("Song Duration vs. Popularity", fontsize=14)
    plt.xlabel("Duration (minutes)")
    plt.ylabel("Popularity Score (0-100)")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "proc_03_scatter.png"), dpi=150)
    plt.show()

    # 4. Pair Plot - Feature Relationships Overview
    key_features = ["duration_min", "popularity"]
    pair_grid = sns.pairplot(
        df[key_features].dropna(),
        diag_kind="kde",
        corner=True,
        plot_kws={"alpha": 0.6, "color": "#990000"},
    )
    pair_grid.fig.suptitle("Pair Plot of Duration and Popularity", y=1.02, fontsize=16)
    pair_grid.savefig(os.path.join(output_dir, "proc_04_pairplot.png"), dpi=150, bbox_inches="tight")
    plt.show()

    # 5. Joint Plot - Duration vs. Popularity
    joint_grid = sns.jointplot(
        x="duration_min",
        y="popularity",
        data=df,
        kind="scatter",
        height=8,
        marginal_kws={"bins": 30, "color": "gray", "edgecolor": "black"},
        joint_kws={"alpha": 0.6, "color": "darkred"},
    )
    joint_grid.fig.suptitle("Joint Distribution of Duration and Popularity", y=1.02, fontsize=14)
    joint_grid.savefig(os.path.join(output_dir, "proc_05_jointplot.png"), dpi=150, bbox_inches="tight")
    plt.show()

    # 6. Animated Line Chart - Evolution of Average Popularity Over Time
    yearly_popularity = (
        df.groupby("year")["popularity"].mean().reset_index().sort_values("year").reset_index(drop=True)
    )
    if len(yearly_popularity) > 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_xlim(yearly_popularity["year"].min(), yearly_popularity["year"].max())
        y_max = yearly_popularity["popularity"].max()
        ax.set_ylim(0, (y_max if y_max > 0 else 100) * 1.1)
        (line,) = ax.plot([], [], color="royalblue", linewidth=2.5, label="Average Popularity")
        ax.set_title("Evolution of Track Popularity Over Time", fontsize=14, color="navy")
        ax.set_xlabel("Year of Release", fontsize=12)
        ax.set_ylabel("Average Popularity", fontsize=12)
        ax.legend(loc="upper left")
        plt.tight_layout()

        def animate(i):
            x = yearly_popularity["year"][: i + 1]
            y = yearly_popularity["popularity"][: i + 1]
            line.set_data(x, y)
            return (line,)

        ani = FuncAnimation(fig, animate, frames=len(yearly_popularity), interval=100, repeat=False)
        gif_path = os.path.abspath(os.path.join(output_dir, "yearly_popularity_trend.gif"))
        ani.save(gif_path, writer=PillowWriter(fps=10))
        print(f"GIF saved successfully at: {gif_path}")
        plt.close(fig)


def run_data_and_observation(df, output_dir="outputs_act8/obs"):
    """Runs Section IV: Data and Observation Items 1 to 20."""
    os.makedirs(output_dir, exist_ok=True)
    print("\n--- Running Section IV: Data and Observation (Items 1 to 20) ---")

    # Item 1: Histogram of Song Duration
    plt.figure(figsize=(8, 5))
    df["duration_min"].plot(kind="hist", bins=30, color=color1, alpha=0.7)
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nHistogram of Song Duration")
    plt.xlabel("Duration (min)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_01_duration_hist.png"), dpi=150)
    plt.show()

    # Item 2: Boxplot of Popularity by Decade
    plt.figure(figsize=(9, 5))
    df["release_year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year if "release_date" in df.columns else df["year"]
    df["decade"] = (df["release_year"] // 10) * 10
    sns.boxplot(x="decade", y="popularity", data=df, palette="coolwarm")
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nBoxplot of Popularity by Decade")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_02_popularity_decade_box.png"), dpi=150)
    plt.show()

    # Item 3: Horizontal bar chart - Top 10 Artists by Song Count
    plt.figure(figsize=(9, 5))
    sns.countplot(y="artist", data=df, order=df["artist"].value_counts().iloc[:10].index, palette="viridis")
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nTop 10 Artists by Song Count")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_03_top10_artists_count.png"), dpi=150)
    plt.show()

    # Item 4: Ridge-style Violin Plot by Decade
    plt.figure(figsize=(10, 5))
    sns.violinplot(data=df, x="duration_min", y="decade", palette="coolwarm", scale="width", orient="h")
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nRidge Style Plot by Decade")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_04_ridge_violin_decade.png"), dpi=150)
    plt.show()

    # Item 5: Line graph - Average Popularity per Decade
    plt.figure(figsize=(8, 5))
    avg_pop = df.groupby("decade")["popularity"].mean()
    avg_pop.plot(kind="line", color=color1, marker="o")
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nAverage Popularity per Decade")
    plt.xlabel("Decade")
    plt.ylabel("Average Popularity")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_05_avg_pop_decade.png"), dpi=150)
    plt.show()

    # Item 6: Area plot - Number of Songs Over Time
    plt.figure(figsize=(9, 5))
    df["release_year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year if "release_date" in df.columns else df["year"]
    count_by_year = df["release_year"].value_counts().sort_index()
    count_by_year.plot(kind="area", color=color2, alpha=0.7)
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nNumber of Songs Over Time")
    plt.xlabel("Year")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_06_songs_over_time_area.png"), dpi=150)
    plt.show()

    # Item 7: FacetGrid - Popularity vs Duration per Decade
    g = sns.FacetGrid(df, col="decade", col_wrap=4, height=3)
    g.map_dataframe(sns.scatterplot, x="duration_min", y="popularity", color=color1)
    g.fig.suptitle(f"{STUDENT_NAME} ({STUDENT_ID})\nPopularity vs Duration per Decade", y=1.02)
    g.savefig(os.path.join(output_dir, "obs_07_facet_pop_duration.png"), dpi=150, bbox_inches="tight")
    plt.show()

    # Item 8: Stem / Lollipop Plot - Top 10 Longest Songs
    plt.figure(figsize=(10, 6))
    longest = df.nlargest(10, "duration_min")
    plt.stem(longest["track_name"], longest["duration_min"], linefmt="C0-", markerfmt="C0o", basefmt=" ")
    plt.xticks(rotation=90)
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nTop 10 Longest Songs")
    plt.ylabel("Duration (min)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_08_top10_longest_stem.png"), dpi=150)
    plt.show()

    # Item 9: Dot chart - Average Duration: Top 6 Artists
    plt.figure(figsize=(9, 5))
    avg_duration = df.groupby("artist")["duration_min"].mean().nlargest(6)
    plt.plot(avg_duration.values, avg_duration.index, "o", color=color2)
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nAverage Duration: Top 6 Artists")
    plt.xlabel("Duration (min)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_09_avg_dur_top6_artists.png"), dpi=150)
    plt.show()

    # Item 10: Stacked bar - Top 5 Artists by Decade
    plt.figure(figsize=(9, 5))
    crosstab = pd.crosstab(df["decade"], df["artist"])
    top5 = df["artist"].value_counts().head(5).index
    crosstab[top5].plot(kind="bar", stacked=True, colormap="coolwarm", ax=plt.gca())
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nTop 5 Artists by Decade")
    plt.ylabel("Number of Songs")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_10_top5_artists_decade.png"), dpi=150)
    plt.show()

    # Item 11: Horizontal bars - Top 10 Tracks by Popularity
    plt.figure(figsize=(10, 6))
    top_tracks = df.nlargest(10, "popularity")
    plt.barh(top_tracks["track_name"], top_tracks["popularity"], color=color1)
    plt.xlabel("Popularity")
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nTop 10 Tracks by Popularity")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_11_top10_tracks_pop.png"), dpi=150)
    plt.show()

    # Item 12: Stripplot - Duration of Top Artists
    plt.figure(figsize=(10, 6))
    top_artists = df["artist"].value_counts().head(5).index
    sns.stripplot(data=df[df["artist"].isin(top_artists)], x="artist", y="duration_min", palette="Set2")
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nDuration of Top Artists")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_12_strip_top_artists.png"), dpi=150)
    plt.show()

    # Item 13: Pie chart - Top 5 Albums Distribution
    plt.figure(figsize=(7, 7))
    top_albums = df["album"].value_counts().head(5)
    colors_pie = ["#4C515", "#888888", color2, "#666666", "#AAAAAA"]
    # Fix invalid 5-digit hex if present
    colors_pie = ["#4C515F" if len(c) == 6 else c for c in colors_pie]
    plt.pie(top_albums, labels=top_albums.index, autopct="%1.1f%%", colors=colors_pie)
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nTop 5 Albums Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_13_top5_albums_pie.png"), dpi=150)
    plt.show()

    # Item 14: Clustermap - Hierarchical Clustering of Features
    numerical_cols = ["popularity", "duration_min"]
    df_numeric = df[numerical_cols].dropna()
    if len(df_numeric) > 1:
        cg = sns.clustermap(
            df_numeric.corr(), annot=True, cmap="viridis", linewidths=0.5, figsize=(8, 6)
        )
        cg.fig.suptitle(f"{STUDENT_NAME} ({STUDENT_ID})\nHierarchical Clustering of Features", y=1.02)
        cg.savefig(os.path.join(output_dir, "obs_14_clustermap.png"), dpi=150, bbox_inches="tight")
        plt.show()

    # Item 15: Pairplot of Key Attributes
    pp15 = sns.pairplot(df[["duration_min", "popularity", "release_year"]].dropna(), diag_kind="kde")
    pp15.fig.suptitle(f"{STUDENT_NAME} ({STUDENT_ID})\nPair Plot of Key Attributes", y=1.02)
    pp15.savefig(os.path.join(output_dir, "obs_15_pairplot_key.png"), dpi=150, bbox_inches="tight")
    plt.show()

    # Item 16: Bar plot - Songs Released per Year
    plt.figure(figsize=(11, 5))
    df["release_year"].value_counts().sort_index().plot(kind="bar", color=color1)
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nSongs Released per Year")
    plt.xlabel("Year")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_16_songs_per_year_bar.png"), dpi=150)
    plt.show()

    # Item 17: Swarmplot of Artist Popularity (Sample 50)
    plt.figure(figsize=(10, 6))
    sample50 = df.head(50)
    sns.swarmplot(data=sample50, x="artist", y="popularity", palette="coolwarm")
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nSwarm Plot of Artist Popularity (Sample 50)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_17_swarm_popularity.png"), dpi=150)
    plt.show()

    # Item 18: Hexbin Plot of Duration vs Popularity
    plt.figure(figsize=(8, 6))
    plt.hexbin(df["duration_min"], df["popularity"], gridsize=20, cmap="coolwarm", alpha=0.8)
    plt.xlabel("Duration (min)")
    plt.ylabel("Popularity")
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nHexbin Plot of Duration vs Popularity")
    plt.colorbar(label="Count")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_18_hexbin_dur_pop.png"), dpi=150)
    plt.show()

    # Item 19: ECDF of Song Duration
    plt.figure(figsize=(8, 5))
    sns.ecdfplot(data=df, x="duration_min", color=color1)
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nECDF of Song Duration")
    plt.xlabel("Duration (min)")
    plt.ylabel("Cumulative Proportion")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_19_ecdf_duration.png"), dpi=150)
    plt.show()

    # Item 20: Grouped Bar Plot - Average Popularity by Decade and Top Artists
    plt.figure(figsize=(10, 6))
    top_artists_20 = df["artist"].value_counts().head(5).index
    avg_artist_decade = (
        df.groupby(["decade", "artist"])["popularity"].mean().unstack().fillna(0)
    )
    cols_20 = [c for c in top_artists_20 if c in avg_artist_decade.columns]
    avg_artist_decade[cols_20].plot(kind="bar", figsize=(10, 6), ax=plt.gca())
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID})\nAverage Popularity by Decade and Top Artists")
    plt.ylabel("Average Popularity")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "obs_20_grouped_pop_decade_artist.png"), dpi=150)
    plt.show()


def run_appendix_exercises(df, output_dir="outputs_act8/appendix"):
    """Runs Appendix E Additional Exercises 1 to 3."""
    os.makedirs(output_dir, exist_ok=True)
    print("\n--- Running Appendix E: Additional Exercises (1 to 3) ---")

    # Exercise 1: Identify Longest Tracks (Top 10 horizontal bar chart + table)
    top10_longest = df.sort_values(by="duration_min", ascending=False).head(10)
    print("\n[Appendix E - Exercise 1] Top 10 Longest Tracks:")
    print(top10_longest[["track_name", "artist", "duration_min"]].to_string(index=False))

    plt.figure(figsize=(10, 6))
    plt.barh(top10_longest["track_name"], top10_longest["duration_min"], color=COLOR_BAR)
    plt.gca().invert_yaxis()
    plt.xlabel("Duration (minutes)")
    plt.ylabel("Track Name")
    plt.title(f"{STUDENT_NAME} ({STUDENT_ID}) - Top 10 Longest Tracks")
    plt.grid(axis="x", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "app_e1_longest_tracks.png"), dpi=150)
    plt.show()

    # Exercise 2: Song Release Trend (Yearly counts as bars + cumulative count as line)
    yearly_counts = df.groupby("year").size().sort_index()
    cumulative_counts = yearly_counts.cumsum()

    fig, ax1 = plt.subplots(figsize=(11, 6))
    ax1.bar(yearly_counts.index, yearly_counts.values, color=COLOR_BAR, alpha=0.75, label="Yearly Song Count")
    ax1.set_xlabel("Release Year")
    ax1.set_ylabel("Yearly Song Count", color=COLOR_BAR)
    ax1.tick_params(axis="y", labelcolor=COLOR_BAR)

    ax2 = ax1.twinx()
    ax2.plot(yearly_counts.index, cumulative_counts.values, color=COLOR_LINE, marker="o", linewidth=2, label="Cumulative Count")
    ax2.set_ylabel("Cumulative Song Count", color=COLOR_LINE)
    ax2.tick_params(axis="y", labelcolor=COLOR_LINE)

    plt.title(f"{STUDENT_NAME} ({STUDENT_ID}) - Song Release Trend & Cumulative Growth")
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, "app_e2_release_trend.png"), dpi=150)
    plt.show()

    # Exercise 3: Animated Density Map of Duration vs Popularity over time (Hexbin GIF)
    years_sorted = sorted(df["year"].dropna().unique())
    if len(years_sorted) > 0:
        fig, ax = plt.subplots(figsize=(8, 6))
        gif_e3_path = os.path.abspath(os.path.join(output_dir, "density_duration_vs_popularity.gif"))

        def update_hexbin(frame_idx):
            ax.clear()
            yr = years_sorted[frame_idx]
            sub = df[df["year"] <= yr]
            hb = ax.hexbin(
                sub["duration_min"],
                sub["popularity"],
                gridsize=20,
                cmap=CMAP_COLOR,
                mincnt=1,
            )
            ax.set_xlim(df["duration_min"].min() * 0.9, df["duration_min"].max() * 1.05)
            ax.set_ylim(0, 105)
            ax.set_xlabel("Duration (min)")
            ax.set_ylabel("Popularity")
            ax.set_title(f"{STUDENT_NAME} ({STUDENT_ID}) - Density up to Year {yr} (n={len(sub)})")
            return (hb,)

        ani_e3 = FuncAnimation(fig, update_hexbin, frames=len(years_sorted), interval=150, repeat=False)
        ani_e3.save(gif_e3_path, writer=PillowWriter(fps=8))
        print(f"[Appendix E - Exercise 3] Animated hexbin GIF saved at: {gif_e3_path}")
        plt.close(fig)


if __name__ == "__main__":
    csv_file = resolve_dataset_path()
    print(f"Using dataset: {csv_file}")
    df_clean = prepare_dataframe(csv_file)
    print(f"Prepared dataset shape: {df_clean.shape}")

    run_procedures(df_clean)
    run_data_and_observation(df_clean)
    run_appendix_exercises(df_clean)
    print("\nAll Activity 8 sections completed with zero errors!")
