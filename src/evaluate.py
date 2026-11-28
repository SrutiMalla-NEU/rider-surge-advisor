"""Score any set of "wait" / "book now" predictions the same way."""
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score


def score(name, y_true, y_pred):
    """Compare predictions (1 = wait, 0 = book now) with what really happened.

    precision: when it says "wait", how often the price really dropped
    recall:    of all real drops, how many it caught
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "rule": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "says_wait": y_pred.mean(),     # share of snapshots where it says "wait"
        "right_waits": tp,              # said wait, price dropped
        "wasted_waits": fp,             # said wait, price did NOT drop
        "missed_drops": fn,             # said book now, but price dropped
    }


def compare_situations(test, situations, share=0.10):
    """In each situation, let the model and the usual-drop rule each say "wait" for their
    top `share` of snapshots, and report how often each was right.

    `test` needs columns: prob (model probability), usual_change_30min, price_dropped.
    `situations` maps a name to a True/False mask over `test`.
    """
    rows = []
    for name, mask in situations.items():
        group = test[mask]
        row = {"situation": name, "snapshots": len(group)}
        if len(group) > 0:
            top_n = max(1, int(len(group) * share))
            row["real_drops"] = group["price_dropped"].mean()
            row["rule_right_when_wait"] = group.nsmallest(top_n, "usual_change_30min")["price_dropped"].mean()
            row["model_right_when_wait"] = group.nlargest(top_n, "prob")["price_dropped"].mean()
        rows.append(row)
    return pd.DataFrame(rows)