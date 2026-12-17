# v2: nearest neighbour on average-pooled images at several scales.
# Better but not reliable: label agreement on non-nevus images 0.93, unique matches 0.95
# (1171 / 1227 at k=14). Thresholds were 0.95 and 0.98, so it was rejected.
# Not standalone: runs inside the notebook after section 3.

Xo, yo = DATA["original"]["test"]; Xc, yc = DATA["corrected"]["test"]

def feats(x, k):
    t = torch.from_numpy(np.array(x)).permute(0, 3, 1, 2).float().to(DEVICE)
    return F.adaptive_avg_pool2d(t, k).flatten(1)

best = None
for k in [28, 14, 7, 4]:
    d = torch.cdist(feats(Xc, k), feats(Xo, k)) / np.sqrt(3 * k * k)
    j = d.argmin(1).cpu().numpy()
    rare = (yo[j] == yc)[yc != 5].mean()
    uniq = len(np.unique(j)) / len(yc)
    print(k, rare, uniq)
    if best is None or rare + uniq > best[0]:
        best = (rare + uniq, k, j, rare, uniq)
