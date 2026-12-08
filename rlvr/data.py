"""Split tasks and calibrate offline group sampling."""

import ast
import json
import math

from rlvr.prompting import prompt_hash


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be a str")
    if not expr.strip():
        raise ValueError("empty expression")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid expression: {expr}") from exc

    def canonical(node: ast.AST) -> str:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                raise ValueError("only integer literals are allowed")
            return str(int(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            if isinstance(node.operand, ast.Constant):
                if isinstance(node.operand.value, bool) or not isinstance(node.operand.value, int):
                    raise ValueError("only integer literals are allowed")
                return str(-int(node.operand.value))
            raise ValueError("unary minus is only allowed before an integer literal")
        if isinstance(node, ast.BinOp):
            left = canonical(node.left)
            right = canonical(node.right)
            if isinstance(node.op, ast.Add):
                a, b = sorted((left, right))
                return f"({a}+{b})"
            if isinstance(node.op, ast.Mult):
                a, b = sorted((left, right))
                return f"({a}*{b})"
            if isinstance(node.op, ast.Sub):
                return f"({left}-{right})"
            raise ValueError("unsupported binary operator")
        raise ValueError(f"unsupported AST node: {type(node).__name__}")

    return canonical(tree.body)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    valid_splits = {"train_pool", "dev", "heldout"}
    split_priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    heldout_set = set(heldout_families)

    validated: list[tuple[str, int, str, dict, str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("id must be a non-empty str")
        if not isinstance(family, str) or not family:
            raise ValueError("family must be a non-empty str")
        if not isinstance(expr, str):
            raise ValueError("expr must be a str")
        if not isinstance(prompt, list):
            raise ValueError("prompt must be a list")
        if split not in valid_splits:
            raise ValueError(f"invalid split: {split}")
        if family not in heldout_set and split not in ("train_pool", "dev"):
            raise ValueError("non-heldout family must have split train_pool or dev")

        fp = expr_fingerprint(expr)
        ph = prompt_hash(prompt)
        canon_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        validated.append((row_id, split_priority[split], canon_json, row, ph, fp))

    validated.sort(key=lambda item: (item[0], item[1], item[2]))

    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_exprs: set[str] = set()
    out: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}

    for row_id, _, _, row, ph, fp in validated:
        if row_id in seen_ids or ph in seen_prompts or fp in seen_exprs:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(ph)
        seen_exprs.add(fp)
        target_split = "heldout" if row["family"] in heldout_set else row["split"]
        out[target_split].append(row)

    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p):
        raise ValueError("p must be a finite number")
    if p < 0.0 or p > 1.0:
        raise ValueError("p must be in [0, 1]")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G must be an int >= 1")
    return float((p ** G) + ((1.0 - p) ** G))


def _validate_passrates(passrates: list[dict]) -> list[dict]:
    seen_ids: set[str] = set()
    rows: list[dict] = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("passrate row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("id must be a non-empty str")
        if row_id in seen_ids:
            raise ValueError(f"duplicate id: {row_id}")
        seen_ids.add(row_id)
        if not isinstance(family, str) or not family:
            raise ValueError("family must be a non-empty str")
        if isinstance(c, bool) or not isinstance(c, int) or not (0 <= c <= 8):
            raise ValueError("c must be an int in [0, 8]")
        if "n" in row:
            n_val = row["n"]
            if isinstance(n_val, bool) or not isinstance(n_val, int) or n_val != 8:
                raise ValueError("n must be 8 when present")
        rows.append(row)
    return rows


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative int")
    if isinstance(lo, bool) or not isinstance(lo, int) or isinstance(hi, bool) or not isinstance(hi, int):
        raise ValueError("lo and hi must be ints")
    if not (0 <= lo <= hi <= 8):
        raise ValueError("must satisfy 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be a bool")

    rows = _validate_passrates(passrates)
    eligible = [r for r in rows if lo <= r["c"] <= hi]
    eligible.sort(key=lambda r: (abs(r["c"] - 4), r["id"]))
    if len(eligible) < n:
        raise ValueError(f"only {len(eligible)} eligible rows, need {n}")
    if n == 0:
        return []
    if not per_family:
        return [r["id"] for r in eligible[:n]]

    by_family: dict[str, list[str]] = {}
    for r in eligible:
        by_family.setdefault(r["family"], []).append(r["id"])

    families = sorted(by_family.keys())
    indices = {fam: 0 for fam in families}
    selected: list[str] = []
    while len(selected) < n:
        for fam in families:
            idx = indices[fam]
            if idx < len(by_family[fam]):
                selected.append(by_family[fam][idx])
                indices[fam] = idx + 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G must be an int >= 1")
    rows = _validate_passrates(passrates)
    id_to_c = {r["id"]: r["c"] for r in rows}

    seen_req: set[str] = set()
    for req_id in ids:
        if not isinstance(req_id, str) or req_id not in id_to_c:
            raise ValueError(f"missing id: {req_id}")
        if req_id in seen_req:
            raise ValueError(f"duplicate id in ids: {req_id}")
        seen_req.add(req_id)

    if not ids:
        return 0.0
    total = sum(zero_std_prob(id_to_c[req_id] / 8.0, G) for req_id in ids)
    return total / len(ids)
