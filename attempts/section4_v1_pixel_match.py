# v1: pixel-level nearest neighbour. Failed: matched 0 / 1227.
# Not standalone: runs inside the notebook after section 3.

Xo, yo = DATA["original"]["test"]; Xc, yc = DATA["corrected"]["test"]
A = torch.from_numpy(np.array(Xo)).reshape(len(Xo), -1).float().to(DEVICE)
B = torch.from_numpy(np.array(Xc)).reshape(len(Xc), -1).float().to(DEVICE)
dist = torch.cdist(B, A) / np.sqrt(A.shape[1])        # RMS διαφορά ανά pixel
d_min, j = dist.min(1)
d_min, j = d_min.cpu().numpy(), j.cpu().numpy()
ok = (d_min < 1.0) & (yo[j] == yc)
matched = np.unique(j[ok])
valid = len(matched) >= 0.98 * len(yc)
print(f"matched {len(matched)} / {len(yc)}  ->", "OK" if valid else "ΔΕΝ είναι αξιόπιστο, παράλειψε την ενότητα")
if valid:
    clean = np.zeros(len(yo), bool); clean[matched] = True
    rows = []
    for seed in SEEDS:
        p = PROBS[("original", seed, "raw")]
        for label, m in [("clean", clean), ("leaked", ~clean)]:
            row = {"seed": seed, "subset": label, "n": int(m.sum()), "ACC": accuracy_score(yo[m], p[m].argmax(1)),
                   "majority_ACC": float((yo[m] == 5).mean()), "ECE": ece(yo[m], p[m])}
            row["AUC"] = macro_auc(yo[m], p[m]) if len(np.unique(yo[m])) == 7 else np.nan
            rows.append(row)
    leak = pd.DataFrame(rows)
    leak.to_csv(f"{OUT}/clean_vs_leaked.csv", index=False)
    display(leak.groupby("subset").mean(numeric_only=True).drop(columns="seed").round(4))
