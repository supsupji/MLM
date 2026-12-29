"""
KE-T5로 "mask는 1개, 토큰 수는 모름" 문제 풀기 (CPU 전용)

입력 : 제1중대는 [MASK] 방향으로 기동하라.
내부 : 제1중대는 <extra_id_0> 방향으로 기동하라.
정답 : <extra_id_0> (정답 토큰 n개) <extra_id_1> </s>
길이는 모델이 <extra_id_1>을 내는 시점으로 정해지므로 미리 알 필요가 없다.

  python span_infill.py check   --model KETI-AIR/ke-t5-base --data data.jsonl
  python span_infill.py eval    --model KETI-AIR/ke-t5-base --data data.jsonl
  python span_infill.py train   --model KETI-AIR/ke-t5-base --data data.jsonl --out out
  python span_infill.py eval    --model out/best --data data.jsonl
  python span_infill.py predict --model out/best --text "제1중대는 [MASK] 방향으로 기동하라."
  python span_infill.py predict --model out/best --text "..." --candidates "북쪽,서쪽 능선"
  python span_infill.py predict --model out/best --text "..." --candidates 후보.txt --only-candidates

jsonl 한 줄: {"text": "문장"}
마스크 위치와 정답을 이미 갖고 있으면: {"text": "... [MASK] ...", "answer": "정답"}
"""
import argparse, json, math, random, re, time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MASK = "[MASK]"
S0, S1 = "<extra_id_0>", "<extra_id_1>"


# ---------------------------------------------------------------- 데이터
def load_rows(path, text_key):
    seen, rows = set(), []
    with open(path, encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if text_key not in obj:
                raise SystemExit(f"{n}번째 줄에 '{text_key}' 키가 없습니다. 있는 키: {list(obj)}")
            text = " ".join(str(obj[text_key]).split())
            ans = obj.get("answer")
            if ans is not None and text.count(MASK) != 1:
                raise SystemExit(f"{n}번째 줄: answer가 있으면 {MASK}가 정확히 1개여야 합니다.")
            if ans is None and len(text.split()) < 2:
                continue
            if (text, ans) not in seen:
                seen.add((text, ans))
                rows.append((text, ans))
    return rows


def split_rows(rows, eval_frac=0.05, seed=0):
    """숫자만 다른 문장은 같은 틀로 보고 한쪽에만 넣는다(정형 문장의 평가 누수 방지)."""
    groups = {}
    for text, ans in rows:
        full = text.replace(MASK, ans) if ans is not None else text
        groups.setdefault(re.sub(r"\d+", "0", full), []).append((text, ans))
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    target, train, dev = max(1, int(len(rows) * eval_frac)), [], []
    for k in keys:
        (dev if len(dev) < target else train).extend(groups[k])
    return train, dev


JOSA = re.compile(r"(?<=[가-힣A-Za-z0-9]{2})(에서|으로|까지|부터|에게|은|는|이|가|을|를|에|로|와|과|의|도)$")


def mask_once(text, rng, max_words):
    """연속된 어절 1~max_words개를 가린다. 짧은 구간일수록 자주 뽑는다.
    끝 문장부호는 가리지 않고, 조사는 절반의 확률로 마스크 밖에 남긴다([MASK]으로)."""
    words = text.split()
    limit = min(max_words, len(words) - 1)
    n = rng.choices(range(1, limit + 1), weights=[1 / k for k in range(1, limit + 1)])[0]
    i = rng.randrange(len(words) - n + 1)
    span = " ".join(words[i:i + n])
    core = span.rstrip(".,!?;:") or span
    if rng.random() < 0.5:
        core = JOSA.sub("", core)
    return " ".join(words[:i] + [MASK + span[len(core):]] + words[i + n:]), core


def to_pair(row, rng, max_words):
    text, ans = row
    return (text, ans) if ans is not None else mask_once(text, rng, max_words)


# ---------------------------------------------------------------- 토큰화
class Codec:
    def __init__(self, tok, max_src):
        self.tok, self.max_src = tok, max_src
        self.s0, self.s1 = tok.convert_tokens_to_ids([S0, S1])
        if tok.unk_token_id in (self.s0, self.s1) or None in (self.s0, self.s1):
            raise SystemExit("토크나이저에 <extra_id_*>가 없습니다. T5 계열 모델인지 확인하세요.")

    def ids(self, s):
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def src(self, masked):
        if masked.count(MASK) != 1:
            raise SystemExit(f"문장에 {MASK}가 정확히 1개 있어야 합니다: {masked}")
        left, right = (self.ids(p.strip()) if p.strip() else [] for p in masked.split(MASK))
        room = self.max_src - 2
        if len(left) + len(right) > room:  # 마스크 주변 문맥을 남기고 자른다
            keep_r = min(len(right), max(room // 2, room - len(left)))
            keep_l = room - keep_r
            left, right = left[len(left) - keep_l:], right[:keep_r]
        return left + [self.s0] + right + [self.tok.eos_token_id]

    def tgt(self, answer):
        return [self.s0] + self.ids(answer) + [self.s1, self.tok.eos_token_id]

    def pad(self, seqs, value):
        m = max(map(len, seqs))
        return torch.tensor([s + [value] * (m - len(s)) for s in seqs])

    def batch(self, pairs):
        x = self.pad([self.src(s) for s, _ in pairs], self.tok.pad_token_id)
        y = self.pad([self.tgt(a) for _, a in pairs], -100)
        return {"input_ids": x, "attention_mask": (x != self.tok.pad_token_id).long(), "labels": y}


# ---------------------------------------------------------------- 추론
@torch.inference_mode()
def generate(model, codec, masked, k=5, beams=10, max_new=32):
    """길이가 다른 후보들을 log P(정답 + 종료토큰)의 합으로 비교한다."""
    model.eval()
    x = torch.tensor([codec.src(masked)])
    start = torch.tensor([[model.config.decoder_start_token_id, codec.s0]])
    banned = [[i] for i in codec.tok.convert_tokens_to_ids([f"<extra_id_{j}>" for j in range(2, 100)])
              if i is not None and i != codec.tok.unk_token_id]
    out = model.generate(
        input_ids=x, attention_mask=torch.ones_like(x), decoder_input_ids=start,
        num_beams=max(beams, k), num_return_sequences=max(beams, k), do_sample=False,
        length_penalty=0.0,           # 0 = 로그확률 합. 기본값 1.0은 긴 답을 유리하게 만든다.
        max_new_tokens=max_new, eos_token_id=codec.s1, pad_token_id=codec.tok.pad_token_id,
        bad_words_ids=banned + [[codec.s0], [codec.tok.eos_token_id]],
        return_dict_in_generate=True, output_scores=True,
    )
    best = {}
    for seq, score in zip(out.sequences.tolist(), out.sequences_scores.tolist()):
        body = seq[2:]
        if codec.s1 not in body:      # max_new 안에 끝나지 않은 후보는 버린다
            continue
        body = body[:body.index(codec.s1)]
        s = codec.tok.decode(body, skip_special_tokens=True).strip()
        if s:
            best[s] = max(best.get(s, -math.inf), score)
    return sorted(best.items(), key=lambda t: -t[1])[:k]


@torch.inference_mode()
def rank(model, codec, masked, candidates, bs=16):
    """후보 목록이 정해져 있을 때: 토큰 수가 달라도 각 후보의 전체 확률로 줄을 세운다."""
    model.eval()
    scored = []
    for i in range(0, len(candidates), bs):
        part = candidates[i:i + bs]
        b = codec.batch([(masked, c) for c in part])
        lp = model(**b).logits.float().log_softmax(-1)
        y = b["labels"]
        tok_lp = lp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        use = (y != -100) & (y != codec.tok.eos_token_id)
        use[:, 0] = False             # <extra_id_0>은 모든 후보에 공통
        scored += zip(part, (tok_lp * use).sum(1).tolist())
    return sorted(scored, key=lambda t: -t[1])


# ---------------------------------------------------------------- 평가 / 학습
@torch.inference_mode()
def dev_loss(model, codec, pairs, bs):
    model.eval()
    total = count = 0
    for i in range(0, len(pairs), bs):
        b = codec.batch(pairs[i:i + bs])
        n = (b["labels"] != -100).sum().item()
        total += model(**b).loss.item() * n
        count += n
    return total / count


def evaluate(model, codec, pairs, show=5):
    top1 = top5 = same_len = 0
    norm = lambda s: "".join(s.split())
    for j, (src, ans) in enumerate(pairs):
        c = [s for s, _ in generate(model, codec, src)]
        top1 += bool(c) and norm(c[0]) == norm(ans)
        top5 += norm(ans) in map(norm, c)
        same_len += bool(c) and len(codec.ids(c[0])) == len(codec.ids(ans))
        if j < show:
            print(f"  {src}\n    정답={ans} | 예측={c}")
    n = len(pairs)
    print(f"n={n}  top1={top1/n:.3f}  top5={top5/n:.3f}  토큰수 일치={same_len/n:.3f}")


def train(a, model, tok, codec, train_rows, dev_pairs):
    rng = random.Random(a.seed)
    if a.freeze_embeddings:
        model.get_input_embeddings().weight.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    steps = max(1, math.ceil(len(train_rows) / (a.batch * a.accum)) * a.epochs)
    warm = max(1, int(steps * 0.05))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    best = dev_loss(model, codec, dev_pairs, a.batch)
    print(f"학습 {len(train_rows)}문장, 총 {steps} step | 학습 전 dev loss {best:.4f}")
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        model.train()
        pairs = [to_pair(r, rng, a.max_words) for r in train_rows]  # 매 epoch 다른 곳을 가린다
        rng.shuffle(pairs)
        chunk = a.batch * a.accum
        for i in range(0, len(pairs), chunk):
            group = sorted(pairs[i:i + chunk], key=lambda p: len(p[0]))  # 패딩 줄이기
            for j in range(0, len(group), a.batch):
                part = group[j:j + a.batch]
                (model(**codec.batch(part)).loss * len(part) / len(group)).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step in (5, 20) or step % 100 == 0:
                print(f"step {step}/{steps}  남은 시간 약 {(time.time()-t0)/step*(steps-step)/3600:.1f}h", flush=True)
        loss = dev_loss(model, codec, dev_pairs, a.batch)
        print(f"epoch {ep+1}: dev loss {loss:.4f}", flush=True)
        if loss < best:
            best = loss
            model.save_pretrained(f"{a.out}/best"); tok.save_pretrained(f"{a.out}/best")
            print(f"  저장: {a.out}/best")
        else:
            print("  dev loss가 나아지지 않아 중단합니다."); break


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "train", "eval", "predict"])
    p.add_argument("--model", default="KETI-AIR/ke-t5-base")
    p.add_argument("--data"); p.add_argument("--text-key", default="text")
    p.add_argument("--out", default="out")
    p.add_argument("--text")
    p.add_argument("--candidates", help="쉼표로 구분한 후보 또는 한 줄에 하나씩 적은 txt 파일. 개수는 자유")
    p.add_argument("--only-candidates", action="store_true", help="모델이 만든 답은 섞지 않는다")
    p.add_argument("--min-ratio", type=float, default=0.05, help="1위 확률의 이 비율 미만인 답은 숨긴다")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-words", type=int, default=3, help="가릴 어절 수의 최댓값")
    p.add_argument("--max-src", type=int, default=128)
    p.add_argument("--limit", type=int, default=0, help="학습 문장 수 제한(시간 측정용)")
    p.add_argument("--n-eval", type=int, default=200)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--freeze-embeddings", action="store_true")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.cmd == "predict" and not a.text:
        p.error("predict에는 --text가 필요합니다.")
    if a.cmd != "predict" and not a.data:
        p.error(f"{a.cmd}에는 --data가 필요합니다.")
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)

    tok = AutoTokenizer.from_pretrained(a.model)
    codec = Codec(tok, a.max_src)

    if a.cmd != "predict":
        rows = load_rows(a.data, a.text_key)
        tr, dev = split_rows(rows)
        if not tr or not dev:
            raise SystemExit("서로 다른 문장 틀이 너무 적어 학습/평가로 나눌 수 없습니다.")
        r = random.Random(12345)
        dev_pairs = [to_pair(x, r, a.max_words) for x in dev]
        r.shuffle(dev_pairs)
        dev_pairs = dev_pairs[:a.n_eval]

    if a.cmd == "check":
        print(f"중복 제거 후 {len(rows)}문장 (학습 {len(tr)}, 평가 {len(dev)})")
        lens = sorted(len(codec.src(to_pair(x, r, a.max_words)[0])) for x in rows[:5000])
        print(f"입력 토큰 수: 중앙값 {lens[len(lens)//2]}, 95% {lens[int(len(lens)*.95)]}, 최대 {lens[-1]}")
        unk = tot = 0
        for t, _ in rows[:5000]:
            ids = codec.ids(t.replace(MASK, "")); tot += len(ids); unk += ids.count(tok.unk_token_id)
        print(f"UNK 비율: {unk/tot:.4%}")
        for s, t in dev_pairs[:3]:
            print("입력:", tok.convert_ids_to_tokens(codec.src(s)))
            print("정답:", tok.convert_ids_to_tokens(codec.tgt(t)))
            print("복원:", repr(tok.decode(codec.ids(t))), "원문:", repr(t))
        return

    model = AutoModelForSeq2SeqLM.from_pretrained(a.model, dtype=torch.float32)
    if a.cmd == "train":
        if a.limit:
            random.Random(a.seed).shuffle(tr); tr = tr[:a.limit]
        train(a, model, tok, codec, tr, dev_pairs)
    elif a.cmd == "eval":
        evaluate(model, codec, dev_pairs)
    else:
        given = []
        if a.candidates:
            is_file = a.candidates.endswith(".txt")
            raw = Path(a.candidates).read_text(encoding="utf-8-sig").splitlines() if is_file else a.candidates.split(",")
            given = list(dict.fromkeys(" ".join(c.split()) for c in raw if c.strip()))
        if a.only_candidates and not given:
            p.error("--only-candidates에는 --candidates가 필요합니다.")
        made = [] if a.only_candidates else [c for c, _ in generate(model, codec, a.text, k=10)]
        res = rank(model, codec, a.text, list(dict.fromkeys(given + made)))
        if not res:
            print("답을 만들지 못했습니다."); return
        top = res[0][1]
        for c, lp in res:
            if lp >= top + math.log(max(a.min_ratio, 1e-12)):
                print(f"{math.exp(lp):.4f}\t{'후보' if c in given else '모델'}\t{c}\t{a.text.replace(MASK, c)}")
        hidden = [c for c in given if dict(res)[c] < top + math.log(max(a.min_ratio, 1e-12))]
        if hidden:
            print("확률이 낮아 숨긴 후보:", ", ".join(hidden))


if __name__ == "__main__":
    main()
