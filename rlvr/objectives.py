"""Scalar exercises for grouped policy objectives."""

import math


def _check_finite_num(val: object, name: str, non_negative: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number")
    if non_negative and val < 0:
        raise ValueError(f"{name} must be non-negative")
    return float(val)


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return math.sqrt(var)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list):
        raise ValueError("rewards must be a list")
    if isinstance(G, bool) or not isinstance(G, int) or G <= 0:
        raise ValueError("G must be a positive int")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale must be 'group', 'batch', or 'none'")
    eps_val = _check_finite_num(eps, "eps", non_negative=True)
    clean_rewards = [_check_finite_num(r, "reward") for r in rewards]

    if len(clean_rewards) % G != 0:
        raise ValueError("len(rewards) must be a multiple of G")
    if not clean_rewards:
        return ([], 0.0)

    batch_std = _sample_std(clean_rewards) if scale == "batch" else 0.0
    num_groups = len(clean_rewards) // G
    advantages: list[float] = []
    zero_std_groups = 0

    for g in range(num_groups):
        grp = clean_rewards[g * G : (g + 1) * G]
        mean_g = sum(grp) / G
        std_g = _sample_std(grp)

        ref_std = batch_std if scale == "batch" else std_g
        if ref_std <= 1e-8:
            zero_std_groups += 1

        if scale == "group":
            denom = std_g + eps_val
        elif scale == "batch":
            denom = batch_std + eps_val
        else:
            denom = 1.0

        for r in grp:
            advantages.append(0.0 if denom == 0.0 else (r - mean_g) / denom)

    return (advantages, zero_std_groups / num_groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    r_val = _check_finite_num(ratio, "ratio", non_negative=True)
    a_val = _check_finite_num(adv, "adv")
    el_val = _check_finite_num(eps_low, "eps_low", non_negative=True)
    eh_val = el_val if eps_high is None else _check_finite_num(eps_high, "eps_high", non_negative=True)

    lo = 1.0 - el_val
    hi = 1.0 + eh_val
    clipped = max(lo, min(hi, r_val))
    return -min(r_val * a_val, clipped * a_val)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token and mask must be lists")
    if len(per_token) != len(mask):
        raise ValueError("per_token and mask must have the same length")
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type must be 'grpo' or 'dapo'")
    if not per_token:
        return 0.0

    comp_means: list[float] = []
    total_loss = 0.0
    total_tokens = 0

    for row_loss, row_mask in zip(per_token, mask):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list):
            raise ValueError("rows must be lists")
        if len(row_loss) != len(row_mask):
            raise ValueError("row_loss and row_mask must have the same length")
        kept: list[float] = []
        for l_val, m_val in zip(row_loss, row_mask):
            l_clean = _check_finite_num(l_val, "token loss")
            if isinstance(m_val, bool) or not isinstance(m_val, int) or m_val not in (0, 1):
                raise ValueError("mask values must be int 0 or 1")
            if m_val == 1:
                kept.append(l_clean)
        if kept:
            comp_means.append(sum(kept) / len(kept))
            total_loss += sum(kept)
            total_tokens += len(kept)
        else:
            comp_means.append(0.0)

    if loss_type == "grpo":
        return sum(comp_means) / len(comp_means)
    return 0.0 if total_tokens == 0 else total_loss / total_tokens
