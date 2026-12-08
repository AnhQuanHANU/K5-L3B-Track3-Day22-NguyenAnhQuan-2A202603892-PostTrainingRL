"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import parse_final_line, verify_final_line


def _extract_content(completion: object) -> str:
    if not isinstance(completion, list) or len(completion) != 1:
        raise ValueError("each completion must be a list of length 1")
    msg = completion[0]
    if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
        raise ValueError("completion[0] must be a dict with str 'content'")
    return msg["content"]


def _validate_token_ids(ids: object) -> list[int]:
    if not isinstance(ids, list):
        raise ValueError("completion_ids elements must be lists")
    for tid in ids:
        if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
            raise ValueError("token IDs must be non-negative ints")
    return ids


def _validate_int(val: object, name: str, min_val: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be an int >= {min_val}")
    return val


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    if not isinstance(completions, list) or not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("completions, answer, and completion_ids must be lists")
    if not (len(completions) == len(answer) == len(completion_ids)):
        raise ValueError("completions, answer, and completion_ids must have the same length")

    max_len = _validate_int(kwargs.get("max_len", 128), "max_len", min_val=1)
    eos_set: set[int] = set()
    eos_id = kwargs.get("eos_token_id", None)
    if eos_id is not None:
        eos_set.add(_validate_int(eos_id, "eos_token_id", min_val=0))
    eos_ids = kwargs.get("eos_token_ids", None)
    if eos_ids is not None:
        if not isinstance(eos_ids, list):
            raise ValueError("eos_token_ids must be a list or None")
        for eid in eos_ids:
            eos_set.add(_validate_int(eid, "eos_token_ids element", min_val=0))

    scores: list[float] = []
    for comp, ans, ids in zip(completions, answer, completion_ids):
        text = _extract_content(comp)
        if not isinstance(ans, str):
            raise ValueError("each answer must be a str")
        tids = _validate_token_ids(ids)
        has_eos = any(tid in eos_set for tid in tids) if eos_set else False
        truncated = len(tids) >= max_len and not has_eos
        scores.append(verify_final_line(text, ans, truncated=truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    if not isinstance(completions, list):
        raise ValueError("completions must be a list")
    return [0.1 if parse_final_line(_extract_content(comp)) is not None else 0.0 for comp in completions]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids must be a list")
    max_len_val = _validate_int(max_len, "max_len", min_val=1)
    cache_val = _validate_int(cache, "cache", min_val=1)
    if cache_val > max_len_val:
        raise ValueError("cache must be <= max_len")

    start = max_len_val - cache_val
    penalties: list[float] = []
    for ids in completion_ids:
        tids = _validate_token_ids(ids)
        length = len(tids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len_val:
            penalties.append(-1.0)
        else:
            penalties.append(-(length - start) / cache_val)
    return penalties
