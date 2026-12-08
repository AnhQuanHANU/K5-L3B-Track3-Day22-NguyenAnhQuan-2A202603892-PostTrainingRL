"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    negatives: list[dict] = []
    for r in rows:
        if not isinstance(r, dict):
            raise ValueError("row must be a dict")
        label = r.get("label")
        truncated = r.get("truncated")
        text = r.get("text")
        answer = r.get("answer")
        if not isinstance(label, bool) or not isinstance(truncated, bool):
            raise ValueError("label and truncated must be bools")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text and answer must be strs")
        if not label:
            negatives.append(r)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    weak_fp = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict_fp = sum(1 for r in negatives if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0)
    n = len(negatives)
    return {"weak": weak_fp / n, "strict": strict_fp / n}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")

    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    id_deltas: dict[str, list[float]] = {}

    for r in rows:
        if not isinstance(r, dict):
            raise ValueError("row must be a dict")
        ckpt = r.get("checkpoint")
        fam = r.get("family")
        item_id = r.get("id")
        text = r.get("text")
        answer = r.get("answer")
        sidx = r.get("sample_idx")
        greedy = r.get("greedy")
        truncated = r.get("truncated")

        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("checkpoint must be a non-empty str")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family must be a non-empty str")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("id must be a non-empty str")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text and answer must be strs")
        if isinstance(sidx, bool) or not isinstance(sidx, int) or sidx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not isinstance(greedy, bool) or not isinstance(truncated, bool):
            raise ValueError("greedy and truncated must be bools")

        if ckpt != "dapo" or greedy:
            continue

        if item_id in id_family and id_family[item_id] != fam:
            raise ValueError("each id must belong to a single family")
        id_family[item_id] = fam

        pair = (item_id, sidx)
        if pair in seen_pairs:
            raise ValueError("duplicate (id, sample_idx) pair")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        id_deltas.setdefault(item_id, []).append(delta)

    if not id_deltas:
        return {}

    fam_id_means: dict[str, list[float]] = {}
    for item_id, deltas in id_deltas.items():
        fam = id_family[item_id]
        fam_id_means.setdefault(fam, []).append(sum(deltas) / len(deltas))

    return {fam: sum(vals) / len(vals) for fam, vals in sorted(fam_id_means.items())}
