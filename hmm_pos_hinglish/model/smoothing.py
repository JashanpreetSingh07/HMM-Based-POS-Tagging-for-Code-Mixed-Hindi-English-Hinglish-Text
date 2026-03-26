from collections import Counter

def laplace(count, total, classes):
    return (count + 1.0) / (total + float(classes))

def add_k(count, total, classes, k=0.5):
    return (count + float(k)) / (total + float(k) * float(classes))

def good_turing_adjustments(counts):
    freq = Counter(counts.values())
    adjusted = {}
    for key, r in counts.items():
        nr = freq.get(r, 0)
        nr1 = freq.get(r + 1, 0)
        if nr > 0:
            adjusted_r = (r + 1) * (nr1 / nr) if nr1 > 0 else r
        else:
            adjusted_r = r
        adjusted[key] = adjusted_r
    total_adjusted = sum(adjusted.values())
    return adjusted, total_adjusted

