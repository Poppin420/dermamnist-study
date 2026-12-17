# Ελεγχόμενο πείραμα: ίδιο test set, αλλάζει μόνο το train
tr = m[m.split == "train"].sort_values("index")
Xtr_all, ytr_all = DATA["original"]["train"]
assert (tr.dx.map({c: i for i, c in enumerate(CLASSES)}).to_numpy() == ytr_all).all()

overlap = tr.lesion_id.isin(test.lesion_id).to_numpy()          # train εικόνες με βλάβη που υπάρχει στο test
rng = np.random.default_rng(123)
drop_random = np.zeros(len(ytr_all), bool)
for c in range(7):                                              # ίδιος αριθμός ανά κλάση, όσο επιτρέπεται
    need = int((overlap & (ytr_all == c)).sum())
    pool = np.where(~overlap & (ytr_all == c))[0]
    drop_random[rng.choice(pool, min(need, len(pool)), replace=False)] = True
    print("E6| class", CLASSES[c], "overlap", need, "random", min(need, len(pool)))

for name, drop in [("no_overlap", overlap), ("random_removed", drop_random)]:
    DATA[name] = {"train": (Xtr_all[~drop], ytr_all[~drop]), "val": DATA["original"]["val"], "test": DATA["original"]["test"]}
    for seed in SEEDS:
        RUNS[(name, seed)] = train(name, seed)

correct = {n: np.mean([(RUNS[(n, s)]["test_logits"].argmax(1).numpy() == yo) for s in SEEDS], axis=0)
           for n in ["original", "no_overlap", "random_removed"]}
rows = []
for n in correct:
    for label, g in groups.items():
        rows.append({"train_set": n, "subset": label, "n_test": int(g.sum()), "ACC": correct[n][g].mean(),
                     "melanoma_recall": correct[n][g & (yo == 4)].mean()})
exp = pd.DataFrame(rows); exp.to_csv(f"{OUT}/leakage_experiment.csv", index=False)
for line in exp.round(4).to_string(index=False).splitlines():
    print("E6|", line)

# 95% CI με bootstrap ανά βλάβη (όχι ανά εικόνα): random_removed μείον no_overlap
lesions = test.lesion_id.to_numpy()
ci_rows = []
for label, g in groups.items():
    diff = (correct["random_removed"] - correct["no_overlap"])[g]
    ids, inv = np.unique(lesions[g], return_inverse=True)
    s, c = np.bincount(inv, weights=diff), np.bincount(inv)
    boot = [s[i].sum() / c[i].sum() for i in (rng.integers(0, len(ids), len(ids)) for _ in range(5000))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    ci_rows.append({"subset": label, "ACC_gain_from_leakage": diff.mean(), "ci_low": lo, "ci_high": hi})
    print("E6| CI", label, round(float(diff.mean()), 4), round(float(lo), 4), round(float(hi), 4))
pd.DataFrame(ci_rows).to_csv(f"{OUT}/leakage_ci.csv", index=False)
print("E6| DONE")
