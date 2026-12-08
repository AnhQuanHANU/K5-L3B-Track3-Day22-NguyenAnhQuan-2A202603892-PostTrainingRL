"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    for val, name in ((n, "n"), (c, "c"), (k, "k")):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{name} must be an int")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("must satisfy 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, and families must be dicts")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters <= 0:
        raise ValueError("iters must be a positive int")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")

    keys_a = set(a.keys())
    keys_b = set(b.keys())
    keys_f = set(families.keys())
    if not keys_a or keys_a != keys_b or keys_a != keys_f:
        raise ValueError("a, b, and families must have the same non-empty key set")

    by_family: dict[str, list[float]] = {}
    all_deltas: list[float] = []
    for item_id in sorted(keys_a):
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("IDs must be non-empty strs")
        fam = families[item_id]
        if not isinstance(fam, str) or not fam:
            raise ValueError("family names must be non-empty strs")
        va = a[item_id]
        vb = b[item_id]
        if (
            isinstance(va, bool)
            or not isinstance(va, (int, float))
            or not math.isfinite(va)
            or isinstance(vb, bool)
            or not isinstance(vb, (int, float))
            or not math.isfinite(vb)
        ):
            raise ValueError("a and b values must be finite numbers")
        delta = float(va) - float(vb)
        all_deltas.append(delta)
        by_family.setdefault(fam, []).append(delta)

    fam_lists = [by_family[fam] for fam in sorted(by_family.keys())]
    total_n = len(all_deltas)
    point_est = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in fam_lists:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (point_est, boot_means[lo_idx], boot_means[hi_idx])


def _summarize_group(group_rows: list[dict], k_vals: list[int]) -> dict:
    by_id: dict[str, list[dict]] = {}
    for r in group_rows:
        by_id.setdefault(r["id"], []).append(r)

    out: dict = {}
    for k in k_vals:
        vals: list[float] = []
        for item_id in sorted(by_id.keys()):
            non_greedy = [r for r in by_id[item_id] if not r["greedy"]]
            n = len(non_greedy)
            c = sum(r["correct"] for r in non_greedy)
            vals.append(pass_at_k(n, c, k))
        out[f"pass_at_{k}"] = sum(vals) / len(vals)

    greedy_rows = [r for r in group_rows if r["greedy"]]
    out["greedy_accuracy"] = sum(r["correct"] for r in greedy_rows) / len(greedy_rows)
    total_rows = len(group_rows)
    out["format_rate"] = sum(1 for r in group_rows if r["formatted"]) / total_rows
    out["truncation_rate"] = sum(1 for r in group_rows if r["truncated"]) / total_rows
    out["mean_length"] = sum(r["length"] for r in group_rows) / total_rows
    return out


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    k_vals: list[int] = []
    seen_k: set[int] = set()
    for k in k_list:
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0 or k in seen_k:
            raise ValueError("k_list must contain unique positive ints")
        seen_k.add(k)
        k_vals.append(k)

    if not rows:
        return {}

    pair_families: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = {}
    pair_greedy: dict[tuple[str, str], int] = {}
    pair_non_greedy: dict[tuple[str, str], int] = {}
    by_ckpt: dict[str, list[dict]] = {}

    for r in rows:
        if not isinstance(r, dict):
            raise ValueError("row must be a dict")
        ckpt = r.get("checkpoint")
        fam = r.get("family")
        item_id = r.get("id")
        sidx = r.get("sample_idx")
        greedy = r.get("greedy")
        formatted = r.get("formatted")
        truncated = r.get("truncated")
        correct = r.get("correct")
        length = r.get("length")

        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("checkpoint must be a non-empty str")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family must be a non-empty str")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("id must be a non-empty str")
        if isinstance(sidx, bool) or not isinstance(sidx, int) or sidx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not isinstance(greedy, bool) or not isinstance(formatted, bool) or not isinstance(truncated, bool):
            raise ValueError("greedy, formatted, and truncated must be bools")
        if isinstance(correct, bool) or not isinstance(correct, int) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ValueError("length must be a non-negative int")

        pair = (ckpt, item_id)
        if pair in pair_families and pair_families[pair] != fam:
            raise ValueError("each (checkpoint, id) pair must have a single family")
        pair_families[pair] = fam

        seen_sidx = pair_samples.setdefault(pair, set())
        if sidx in seen_sidx:
            raise ValueError("duplicate sample_idx in (checkpoint, id)")
        seen_sidx.add(sidx)

        if greedy:
            pair_greedy[pair] = pair_greedy.get(pair, 0) + 1
        else:
            pair_non_greedy[pair] = pair_non_greedy.get(pair, 0) + 1

        by_ckpt.setdefault(ckpt, []).append(r)

    max_k = max(k_vals) if k_vals else 0
    for pair in pair_families:
        if pair_greedy.get(pair, 0) != 1:
            raise ValueError("each (checkpoint, id) pair must have exactly one greedy sample")
        ng_count = pair_non_greedy.get(pair, 0)
        if ng_count < 1 or max_k > ng_count:
            raise ValueError("each (checkpoint, id) pair must have >= 1 and >= max(k_list) non-greedy samples")

    result: dict = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        ckpt_summary = _summarize_group(ckpt_rows, k_vals)
        fam_groups: dict[str, list[dict]] = {}
        for r in ckpt_rows:
            fam_groups.setdefault(r["family"], []).append(r)
        ckpt_summary["by_family"] = {
            fam: _summarize_group(fam_groups[fam], k_vals) for fam in sorted(fam_groups.keys())
        }
        result[ckpt] = ckpt_summary
    return result
