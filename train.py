"""Train the sign classifier from the samples recorded with collect.py.

Usage:
    python train.py            # train and save the model
    python train.py --list     # just show how many samples each sign has
    python train.py --remove hello   # delete all samples for one sign
"""
import argparse
import csv
import pickle
from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from hands import CLASSIFIER_PATH, DATA_PATH, FEATURE_SIZE


def load_rows():
    if not DATA_PATH.exists():
        raise SystemExit("No data yet. Record some signs first:  python collect.py hello")
    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        return [r for r in csv.reader(f) if len(r) == FEATURE_SIZE + 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="Show sample counts and exit")
    ap.add_argument("--remove", metavar="LABEL", help="Delete every sample of this sign")
    args = ap.parse_args()

    rows = load_rows()

    if args.remove:
        kept = [r for r in rows if r[0] != args.remove]
        with open(DATA_PATH, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(kept)
        print(f'Removed {len(rows) - len(kept)} samples of "{args.remove}". Run train.py again.')
        return

    counts = Counter(r[0] for r in rows)
    print("Samples per sign:")
    for label, n in sorted(counts.items()):
        warn = "   <- record more (aim for 150+)" if n < 100 else ""
        print(f"  {label:<20} {n}{warn}")
    if args.list:
        return
    if len(counts) < 2:
        raise SystemExit("\nYou need at least 2 different signs to train. Record another one.")

    y = np.array([r[0] for r in rows])
    X = np.array([r[1:] for r in rows], dtype=np.float32)

    clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)

    # Hold out 20% to report an honest accuracy score.
    if min(counts.values()) >= 5:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        clf.fit(X_tr, y_tr)
        print("\nAccuracy on held-out samples:")
        print(classification_report(y_te, clf.predict(X_te), zero_division=0))

    clf.fit(X, y)  # final model uses all the data
    CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CLASSIFIER_PATH, "wb") as f:
        pickle.dump(clf, f)
    print(f"Saved model with {len(counts)} signs to {CLASSIFIER_PATH}")
    print("Now run:  python translate.py")


if __name__ == "__main__":
    main()
