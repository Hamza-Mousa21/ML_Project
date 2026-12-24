"""Read-only checks for team model artifacts. Run from repository root."""
import argparse
from pathlib import Path
import json
import sys
import numpy as np
import sklearn
import xgboost
from . import ml_service as ml

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full",action="store_true",help="Reproduce archived fixed test metrics without fitting.")
    args=parser.parse_args()
    print("Versions:",sklearn.__version__,xgboost.__version__)
    if sklearn.__version__!="1.9.1" or xgboost.__version__!="3.4.1":
        raise SystemExit("Use the exact versions specified by the team.")
    d=ml.official()
    print("Official:",len(d["train"]),len(d["test"]),len(ml.FIELDS))
    rows=[]
    failures=[]
    for key,(label,stem,_) in ml.MODELS.items():
        print("\n"+label,flush=True)
        archive=ml.archive(key)
        if not archive:
            print("  No archived results")
            failures.append(key+" missing result")
            continue
        f1=archive["cv"].get("f1",{}).get("mean")
        print("  CV F1:",f1,"| recorded test F1:",archive["test"].get("f1"),flush=True)
        rows.append((f1 if f1 is not None else -1,key))
        try:
            model=ml.load_saved(key)
            sample=d["train"][ml.FIELDS].iloc[:3]
            preds=model.predict(sample)
            score=ml.ranking_score(model,sample)
            assert set(preds).issubset({0,1}) and np.isfinite(score).all()
            print("  PASS: schema and prediction;", "probability" if hasattr(model,"predict_proba") else "decision margin",flush=True)
            if args.full:
                actual=ml.metric_obj(model,d["test"][ml.FIELDS],d["test"][ml.TARGET])
                expected=archive["test"]
                differences={k:(expected.get(k),actual[k]) for k in ("accuracy","precision","recall","f1","f2","roc_auc") if expected.get(k) is not None and abs(expected[k]-actual[k])>1e-6}
                if expected.get("confusion_matrix") and expected["confusion_matrix"]!=actual["confusion_matrix"]:
                    differences["confusion_matrix"]=(expected["confusion_matrix"],actual["confusion_matrix"])
                if differences:
                    print("  MISMATCH:",differences,flush=True)
                    failures.append(key+" metric mismatch")
                else: print("  PASS: reproduced archived fixed test metrics",flush=True)
        except Exception as exc:
            print("  UNAVAILABLE:",str(exc),flush=True)
            # Dummy is a results-only baseline if no matching artifact was published.
            if key!="dummy_classifier": failures.append(key+" "+str(exc))
    print("\nRecorded CV F1 ranking:")
    for f1,key in sorted(rows,reverse=True): print(key,round(f1,6))
    if failures:
        print("\nNeeds review:",*failures,sep="\n")
        return 1
    print("\nPASS. No files changed and no models fitted.")
    return 0
if __name__=="__main__":sys.exit(main())
