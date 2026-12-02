
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "outputs"

RANDOM_STATE = 42
FINAL_K = 4

CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]


def evaluate_clusters(X_scaled):
    """Evaluate K-means configurations from K=2 to K=8."""

    print("\n" + "=" * 70)
    print("K-MEANS CLUSTER EVALUATION")
    print("=" * 70)

    results = []
    models = {}

    for k in range(2, 9):

        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=RANDOM_STATE
        )

        labels = model.fit_predict(X_scaled)

        results.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(
                X_scaled, labels
            )
        })

        models[k] = model

    results_df = pd.DataFrame(results)

    results_df["inertia_reduction_pct"] = (
        -results_df["inertia"].pct_change() * 100
    )

    print(
        results_df.round(4).to_string(index=False)
    )

    best_silhouette = results_df.loc[
        results_df["silhouette"].idxmax()
    ]

    print(
        f"\nHighest silhouette K: "
        f"{int(best_silhouette['k'])}"
    )

    print(f"Selected K: {FINAL_K}")

    print(
        "Selection rationale: K=4 provides a "
        "practical balance between compactness "
        "and business interpretability."
    )

    references = {
        2: (3728.2, 0.420),
        3: (2813.0, 0.346),
        4: (2193.9, 0.340),
        5: (1781.1, 0.343),
        6: (1502.5, 0.344),
        7: (1292.8, 0.364),
        8: (1191.4, 0.336)
    }

    print("\nReference checkpoint validation:")

    for row in results_df.itertuples():

        ref_inertia, ref_silhouette = (
            references[row.k]
        )

        inertia_error = abs(
            row.inertia - ref_inertia
        ) / ref_inertia

        silhouette_error = abs(
            row.silhouette - ref_silhouette
        )

        passed = (
            inertia_error <= 0.05
            and silhouette_error <= 0.03
        )

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"K={row.k}: "
            f"Inertia={row.inertia:.2f}, "
            f"Silhouette={row.silhouette:.4f}"
        )

        assert passed, (
            f"K={row.k} outside reference tolerance"
        )

    return results_df, models[FINAL_K]


def profile_segments(subscribers, model):
    """Profile and name segments after unsupervised clustering."""

    print("\n" + "=" * 70)
    print("CUSTOMER SEGMENT PROFILING")
    print("=" * 70)

    segmented = subscribers.copy()

    segmented["segment_id"] = model.labels_

    profile = (
        segmented
        .groupby("segment_id")
        .agg(
            size=("subscriber_id", "size"),
            mean_tenure=("tenure_months", "mean"),
            mean_weekly_hours=(
                "hours_watched_per_week", "mean"
            ),
            mean_monthly_recharge=(
                "monthly_recharge_inr", "mean"
            ),
            churn_rate=("churned", "mean")
        )
    )

    profile["churn_rate"] *= 100

    premium_id = profile[
        "mean_monthly_recharge"
    ].idxmax()

    at_risk_id = profile[
        "churn_rate"
    ].idxmax()

    assert premium_id != at_risk_id

    names = {
        premium_id: "Premium",
        at_risk_id: "At-Risk"
    }

    remaining = profile.drop(
        index=[premium_id, at_risk_id]
    )

    loyal_id = remaining["mean_tenure"].idxmax()

    names[loyal_id] = "Loyal"

    for segment_id in remaining.index:

        if segment_id != loyal_id:
            names[segment_id] = "Value-Conscious"

    actions = {
        "Premium": (
            "Provide priority support and "
            "personalized premium benefits."
        ),
        "At-Risk": (
            "Initiate proactive retention outreach."
        ),
        "Loyal": (
            "Reward continued subscription "
            "and long-term loyalty."
        ),
        "Value-Conscious": (
            "Recommend affordable plans and "
            "relevant add-on packs."
        )
    }

    profile["segment_name"] = (
        profile.index.map(names)
    )

    profile["recommended_action"] = (
        profile["segment_name"].map(actions)
    )

    segmented["segment_name"] = (
        segmented["segment_id"].map(names)
    )

    print(
        profile.round(4).to_string()
    )

    print("\nSegment names and recommended actions:")

    for segment_id, row in profile.iterrows():

        print(
            f"\nSegment {segment_id}: "
            f"{row['segment_name']}"
        )

        print(f"Subscribers: {int(row['size'])}")

        print(
            f"Churn rate: {row['churn_rate']:.2f}%"
        )

        print(
            f"Action: {row['recommended_action']}"
        )

    assert profile["size"].sum() == 2400
    assert profile["segment_name"].nunique() == 4
    assert segmented["segment_name"].notna().all()

    print("\n[PASS] All subscribers assigned to segments.")
    print("[PASS] Churn used only for post-clustering profiling.")

    return segmented, profile, names


def assign_new_subscriber(scaler, model, names):
    """Assign a new subscriber using manual Euclidean distances."""

    print("\n" + "=" * 70)
    print("NEW SUBSCRIBER ASSIGNMENT")
    print("=" * 70)

    new_subscriber = pd.DataFrame(
        [[4, 15, 520]],
        columns=CLUSTER_FEATURES
    )

    print("\nNew subscriber:")
    print(new_subscriber.to_string(index=False))

    raw_values = new_subscriber.to_numpy()[0]

    # Manually calculate standardized feature values.
    scaled_values = (
        raw_values - scaler.mean_
    ) / scaler.scale_

    sklearn_scaled = scaler.transform(
        new_subscriber
    )[0]

    np.testing.assert_allclose(
        scaled_values,
        sklearn_scaled
    )

    scaling_details = pd.DataFrame({
        "feature": CLUSTER_FEATURES,
        "raw_value": raw_values,
        "mean": scaler.mean_,
        "scale": scaler.scale_,
        "standardized_value": scaled_values
    })

    print("\nManual standardization:")

    print(
        scaling_details.round(6)
        .to_string(index=False)
    )

    centroid_rows = []

    for segment_id, centroid in enumerate(
        model.cluster_centers_
    ):

        squared_differences = (
            scaled_values - centroid
        ) ** 2

        distance = np.sqrt(
            squared_differences.sum()
        )

        centroid_rows.append({
            "segment_id": segment_id,
            "segment_name": names[segment_id],
            "centroid_tenure": centroid[0],
            "centroid_hours": centroid[1],
            "centroid_recharge": centroid[2],
            "distance": distance
        })

    distances = (
        pd.DataFrame(centroid_rows)
        .sort_values("distance")
    )

    print("\nCentroids and manual Euclidean distances:")

    print(
        distances.round(6)
        .to_string(index=False)
    )

    manual_segment = int(
        distances.iloc[0]["segment_id"]
    )

    predicted_segment = int(
        model.predict(
            sklearn_scaled.reshape(1, -1)
        )[0]
    )

    print(f"\nManual assignment: {manual_segment}")
    print(f"K-means prediction: {predicted_segment}")

    print(
        f"Assigned segment: {names[manual_segment]}"
    )

    print(
        f"Nearest distance: "
        f"{distances.iloc[0]['distance']:.6f}"
    )

    print(
        f"Second nearest distance: "
        f"{distances.iloc[1]['distance']:.6f}"
    )

    assert manual_segment == predicted_segment

    print("\n[PASS] Manual assignment matches K-means.")

    return distances


def save_segments(segmented):
    """Save the required subscriber segment output."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    columns = [
        "subscriber_id",
        "segment_id",
        "segment_name"
    ]

    output = segmented[columns].copy()

    assert len(output) == 2400
    assert output["subscriber_id"].is_unique
    assert output["segment_name"].notna().all()

    output_path = OUTPUT_DIR / "segments.csv"

    output.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 70)
    print("SEGMENT OUTPUT")
    print("=" * 70)

    print(f"Saved: {output_path}")
    print(f"Rows: {len(output)}")

    print("\nFirst five records:")
    print(output.head().to_string(index=False))

    print("\n[PASS] Segment output schema verified.")


def main():
    """Execute subscriber clustering and segment assignment."""

    subscribers = pd.read_csv(
        CLEAN_DIR / "subscribers.csv"
    )

    assert len(subscribers) == 2400
    assert subscribers["subscriber_id"].is_unique

    X = subscribers[CLUSTER_FEATURES]

    assert X.notna().all().all()

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    print("\n" + "=" * 70)
    print("CLUSTERING DATA PREPARATION")
    print("=" * 70)

    print(f"Subscribers: {len(subscribers)}")
    print(f"Input features: {CLUSTER_FEATURES}")
    print(f"Scaled shape: {X_scaled.shape}")

    print(
        f"Scaled means: "
        f"{X_scaled.mean(axis=0).round(6)}"
    )

    print(
        f"Scaled standard deviations: "
        f"{X_scaled.std(axis=0).round(6)}"
    )

    results, model = evaluate_clusters(X_scaled)

    segmented, profile, names = profile_segments(
        subscribers,
        model
    )

    distances = assign_new_subscriber(
        scaler,
        model,
        names
    )

    save_segments(segmented)

    print("\n" + "=" * 70)
    print("SUCCESS: CUSTOMER SEGMENTATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
