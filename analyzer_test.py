import statistics
import re
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from scipy.stats import ( ttest_rel, ttest_ind, wilcoxon, mannwhitneyu, shapiro, spearmanr )

LOG_FOLDER = "resultaten"
file_name = "plots"


timestamp_pattern = re.compile(r"\[(.*?)\]\s*(.*)")
file_pattern = re.compile(r"candidate_([AB])(\d+)_(\d+)_log\.txt$")
# groups: group (A/B), participant_number, version_number

PREFERENCE_MAP = {
    "A": 1,
    "B": 2,
    "C": 3
}


# ==========================================================
# Extract from folder
# ==========================================================
def get_log_files(folder):
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError("Folder not found.")
    return list(folder.glob("*.txt"))


# ==========================================================
# Parse files to blocks
# ==========================================================
def parse_file(filepath):
    blocks = []
    current = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            match = timestamp_pattern.match(line)
            if not match:
                continue

            ts_str, content = match.groups()
            ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))

            current.append((ts, content))

            if content == "**End reached**":
                blocks.append(current)
                current = []

    return blocks

def parse_preferences_file(filepath):
    """
    Returns a list of tuples:
    (candidate, participant_id, dict of test version ratings)
    Example:
    ('A', '1', {'A':4, 'B':3, 'C':5})
    """
    data = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                left, rest = line.split(":")
                participant_id = left.strip()

                candidate = participant_id[0]   # A or B
                pid = participant_id[1:]        # number

                ratings_part = rest.split(";")[0]
                ratings = {}

                for item in ratings_part.split(","):
                    item = item.strip()
                    key = item[0]               # A, B, C (versions)
                    value = int(item[1:])       # rating
                    ratings[key] = value

                data.append((candidate, pid, ratings))

            except Exception:
                print(f"Skipping malformed line: {line}")
                continue

    return data

def analyze_blocks(blocks):
    times, clicks = [], []

    for block in blocks:
        start, end = block[0][0], block[-1][0]
        times.append((end - start).total_seconds())
        clicks.append(len(block) - 1)

    return times, clicks


# ==========================================================
# Store into groups
# ==========================================================
def load_grouped_data():
    files = get_log_files(LOG_FOLDER)

    # Prepare groups: 1, 2, 3, plus 2A, 2B, 3A, 3B
    data = {
        "1": {"time": [], "clicks": [], "satisfaction": []},
        "3": {"time": [], "clicks": [], "satisfaction": []},
        "2": {"time": [], "clicks": [], "satisfaction": []},
        "2A": {"time": [], "clicks": [], "satisfaction": []},
        "2B": {"time": [], "clicks": [], "satisfaction": []},
        "3A": {"time": [], "clicks": [], "satisfaction": []},
        "3B": {"time": [], "clicks": [], "satisfaction": []},
    }

    for file in files:
        match = file_pattern.match(file.name)
        if not match:
            continue

        group, pid, version = match.groups()
        version = int(version)

        blocks = parse_file(file)
        times, clicks = analyze_blocks(blocks)

        if not times:
            continue

        mean_time = statistics.mean(times)
        mean_clicks = statistics.mean(clicks)

        key_general = str(version)
        # store general version (1, 2, 3)
        if key_general in data:
            data[key_general]["time"].append(mean_time)
            data[key_general]["clicks"].append(mean_clicks)

        # store specific group (2A, 2B, 3A, 3B) only for versions 2 and 3
        if version in (2, 3):
            key_specific = f"{version}{group}"
            if key_specific in data:
                data[key_specific]["time"].append(mean_time)
                data[key_specific]["clicks"].append(mean_clicks)

    return data

def add_preferences_to_data(data, pref_file):
    pref_data = parse_preferences_file(pref_file)

    for candidate, pid, ratings in pref_data:
        for label, score in ratings.items():
            if label not in PREFERENCE_MAP:
                continue

            version = PREFERENCE_MAP[label]
            key_general = str(version)

            # add to general group (1,2,3)
            if key_general in data:
                data[key_general]["satisfaction"].append(score)

            # only split A/B for version 2 and 3
            if version in (2, 3):
                key_specific = f"{version}{candidate}"
                if key_specific in data:
                    data[key_specific]["satisfaction"].append(score)

# ==========================================================
# Statistics
# ==========================================================
def describe(data):
    """
    Returns a dictionary with descriptive statistics for a single group:
      - n: number of observations
      - mean: mean value
      - sd: standard deviation
    """
    if not data:
        return {"n": 0, "mean": None, "sd": None}

    return {
        "n": len(data),
        "mean": statistics.mean(data),
        "sd": statistics.stdev(data) if len(data) > 1 else 0.0
    }

def run_shapiro(data, label=""):
    """
    Performs Shapiro-Wilk test and returns a human-readable string
    """
    if len(data) < 3:
        return f"{label}: Not enough data for Shapiro-Wilk test"

    stat, p_value = shapiro(data)
    normality = "likely NORMAL" if p_value > 0.05 else "likely NOT normal"

    return f"{label} → W={stat:.4f}, p={p_value:.4f} → Differences are {normality}"


def cohens_d_paired(a, b):
    """
    Cohen's d for paired samples: mean difference / SD of differences
    """
    if len(a) != len(b) or len(a) < 2:
        return None

    diffs = [x - y for x, y in zip(a, b)]
    mean_diff = statistics.mean(diffs)
    sd_diff = statistics.stdev(diffs)
    return mean_diff / sd_diff if sd_diff != 0 else float("inf")


# ==========================================================
# Plotting
# ==========================================================
def boxplot(data_dict, filename, metric="time"):
    labels = []
    values = []

    for key, val in data_dict.items():
        if val[metric]:
            labels.append(key)
            values.append(val[metric])

    plt.figure()
    plt.boxplot(values, labels=labels)
    plt.title(f"Boxplot ({metric})")
    plt.ylabel(metric)
    plt.savefig(f"{file_name}/{filename}", dpi=300, bbox_inches="tight")
    plt.show()

def boxplot_versions(data, filename, metric="time"):
    labels = ["V1", "V2", "V3"]
    values = [
        data["1"][metric],
        data["2"][metric],
        data["3"][metric]
    ]

    plt.figure()
    plt.boxplot(values, labels=labels)
    plt.title(f"{metric.capitalize()} per version")
    plt.ylabel(metric.capitalize())
    plt.xlabel("Version")
    plt.savefig(f"{file_name}/{filename}_{metric}", dpi=300, bbox_inches="tight")
    plt.show()

def barplot_satisfaction(data, filename):
    versions = ["1", "2", "3"]
    labels = ["V1", "V2", "V3"]
    likert_scale = [1, 2, 3, 4, 5]

    # Count frequencies per version
    counts = {}
    for v in versions:
        counts[v] = [data[v]["satisfaction"].count(i) for i in likert_scale]

    x = range(len(likert_scale))
    width = 0.25

    plt.figure()

    for i, v in enumerate(versions):
        offset = [(xi + (i - 1) * width) for xi in x]
        plt.bar(offset, counts[v], width=width, label=labels[i])

    plt.xticks(x, likert_scale)
    plt.xlabel("Satisfaction (Likert scale)")
    plt.ylabel("Count")
    plt.title("Satisfaction distribution per version")
    plt.legend()
    plt.savefig(f"{file_name}/{filename}", dpi=300, bbox_inches="tight")
    plt.show()

def scatter_plot(x, y, x_label, y_label, title):
    plt.figure()
    plt.scatter(x, y)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.savefig(f"{file_name}/{title}", dpi=300, bbox_inches="tight")
    plt.show()

def distribution_plot(data, title="Distribution"):
    plt.figure()
    plt.hist(data, bins=10)
    plt.title(title)
    plt.show()


# ==========================================================
# Statistical tests
# ==========================================================
# def run_shapiro(data):
#     if len(data) < 3:
#         return None
#     return shapiro(data)
def run_shapiro(data, label=""):
    if len(data) < 3:
        return f"{label}: Not enough data for Shapiro-Wilk test"

    stat, p_value = shapiro(data)
    normality = "likely NORMAL" if p_value > 0.05 else "likely NOT normal"
    return f"{label} → W={stat:.4f}, p={p_value:.4f} → Differences are {normality}"


def paired_ttest(a, b):
    return ttest_rel(a, b)


def independent_ttest(a, b):
    return ttest_ind(a, b)


def run_wilcoxon(a, b):
    return wilcoxon(a, b)


def run_mannwhitney(a, b):
    return mannwhitneyu(a, b)


def run_spearman(a, b):
    return spearmanr(a, b)


# ==========================================================
# Main
# ==========================================================
def main():
    data = load_grouped_data()
    add_preferences_to_data(data, "preferences.txt")

    print("\n=== DESCRIPTIVE STATISTICS ===")
    for group, values in data.items():
        time_stats = describe(values["time"])
        click_stats = describe(values["clicks"])
        satis_stats = describe(values["satisfaction"])

        print(f"\nGroup {group}")
        print(" Time:", time_stats)
        print(" Clicks:", click_stats)
        print(" Satisfaction:", satis_stats)

    # ------------------------------
    # Shapiro test (Time + Clicks)
    # ------------------------------
    print("\n=== SHAPIRO TEST ===")
    for group, values in data.items():
        t = run_shapiro(values["time"])
        c = run_shapiro(values["clicks"])

        print(f"\nGroup {group}")
        print(" Time:", t)
        print(" Clicks:", c)

    # ------------------------------
    # Tests:
    # ------------------------------
    if data["1"]["time"] and data["2"]["time"]:
        t_stat = paired_ttest(data["1"]["time"], data["2"]["time"])
        print("\nPaired t-test (Time 1 vs 2):", t_stat)
    if data["1"]["clicks"] and data["2"]["clicks"]:
        t_stat = run_wilcoxon(data["1"]["clicks"], data["2"]["clicks"])
        print("\nWilcoxon (Clicks 1 vs 2):", t_stat)
    if data["1"]["satisfaction"] and data["2"]["satisfaction"]:
        t_stat = run_wilcoxon(data["1"]["satisfaction"], data["2"]["satisfaction"])
        print("\nWilcoxon (satisfaction 1 vs 2):", t_stat)


    if data["1"]["time"] and data["3"]["time"]:
        t_stat = paired_ttest(data["1"]["time"], data["3"]["time"])
        print("\nPaired t-test (Time 1 vs 3):", t_stat)
    if data["1"]["clicks"] and data["3"]["clicks"]:
        t_stat = run_wilcoxon(data["1"]["clicks"], data["3"]["clicks"])
        print("\nWilcoxon (Clicks 1 vs 3):", t_stat)
    if data["1"]["satisfaction"] and data["3"]["satisfaction"]:
        t_stat = run_wilcoxon(data["1"]["satisfaction"], data["3"]["satisfaction"])
        print("\nWilcoxon (satisfaction 1 vs 3):", t_stat)



    if data["2"]["time"] and data["3"]["time"]:
        t_stat = paired_ttest(data["2"]["time"], data["3"]["time"])
        print("\nPaired t-test (Time 2 vs 3):", t_stat)
    if data["2"]["clicks"] and data["3"]["clicks"]:
        t_stat = run_wilcoxon(data["2"]["clicks"], data["3"]["clicks"])
        print("\nWilcoxon (Clicks 2 vs 3):", t_stat)
    if data["2"]["satisfaction"] and data["3"]["satisfaction"]:
        t_stat = run_wilcoxon(data["2"]["satisfaction"], data["3"]["satisfaction"])
        print("\nWilcoxon (satisfaction 2 vs 3):", t_stat)
    
    if data["2A"]["time"] and data["2B"]["time"]:
        t_stat = independent_ttest(data["2A"]["time"], data["2B"]["time"])
        print("\nIndependent t-test (Time 2A vs 2B):", t_stat)
    if data["2A"]["clicks"] and data["2B"]["clicks"]:
        t_stat = run_mannwhitney(data["2A"]["clicks"], data["2B"]["clicks"])
        print("\nMann-Whitney U test (Clicks 2A vs 2B):", t_stat)
    if data["2A"]["satisfaction"] and data["2B"]["satisfaction"]:
        t_stat = run_mannwhitney(data["2A"]["satisfaction"], data["2B"]["satisfaction"])
        print("\nMann-Whitney U test (Satisfaction 2A vs 2B):", t_stat)
    
    if data["3A"]["time"] and data["3B"]["time"]:
        t_stat = independent_ttest(data["3A"]["time"], data["3B"]["time"])
        print("\nIndependent t-test (Time 3A vs 3B):", t_stat)
    if data["3A"]["clicks"] and data["3B"]["clicks"]:
        t_stat = run_mannwhitney(data["3A"]["clicks"], data["3B"]["clicks"])
        print("\nMann-Whitney U test (Clicks 3A vs 3B):", t_stat)
    if data["3A"]["satisfaction"] and data["3B"]["satisfaction"]:
        t_stat = run_mannwhitney(data["3A"]["satisfaction"], data["3B"]["satisfaction"])
        print("\nMann-Whitney U test (Satisfaction 3A vs 3B):", t_stat)

    if data["2"]["time"] and data["2"]["satisfaction"]:
        t_stat = run_spearman(data["2"]["time"], data["2"]["satisfaction"])
        print("\nSpearman correlation (version 2 time vs satisfaction):", t_stat)
    if data["2"]["clicks"] and data["2"]["satisfaction"]:
        t_stat = run_spearman(data["2"]["clicks"], data["2"]["satisfaction"])
        print("\nSpearman correlation (Version 2 clicks vs satisfaction):", t_stat)
    
    if data["3"]["time"] and data["3"]["satisfaction"]:
        t_stat = run_spearman(data["3"]["time"], data["3"]["satisfaction"])
        print("\nSpearman correlation (version 3 time vs satisfaction):", t_stat)
    if data["3"]["clicks"] and data["3"]["satisfaction"]:
        t_stat = run_spearman(data["3"]["clicks"], data["3"]["satisfaction"])
        print("\nSpearman correlation (Version 3 clicks vs satisfaction):", t_stat)
    

    # ------------------------------
    # Plots
    # ------------------------------
    # boxplot(data, metric="time")
    # boxplot(data, metric="clicks")
    boxplot_versions(data, "boxplot_time" , metric="time")
    boxplot_versions(data, "boxplot_clicks", metric="clicks")

    barplot_satisfaction(data, "satisfaction")

    # Version 2
    scatter_plot(
        data["2"]["time"],
        data["2"]["satisfaction"],
        "Time",
        "Satisfaction",
        "V2 Time vs Satisfaction"
    )

    scatter_plot(
        data["2"]["clicks"],
        data["2"]["satisfaction"],
        "Clicks",
        "Satisfaction",
        "V2 Clicks vs Satisfaction"
    )

    # Version 3
    scatter_plot(
        data["3"]["time"],
        data["3"]["satisfaction"],
        "Time",
        "Satisfaction",
        "V3 Time vs Satisfaction"
    )

    scatter_plot(
        data["3"]["clicks"],
        data["3"]["satisfaction"],
        "Clicks",
        "Satisfaction",
        "V3 Clicks vs Satisfaction"
    )

    # distribution_plot(data["2"]["time"], "Version 2 Time Distribution")
    # distribution_plot(data["2"]["clicks"], "Version 2 Click Distribution")
    
    # distribution_plot(data["3"]["time"], "Version 3 Time Distribution")
    # distribution_plot(data["3"]["clicks"], "Version 3 Click Distribution")


if __name__ == "__main__":
    main()