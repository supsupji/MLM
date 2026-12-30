"""
text만 있는 jsonl에서 연속 토큰 1~N개를 무작위로 빼 학습 데이터를 만든다.

입력 한 줄: {"text": "한시방향23척위치확인할것"}
출력 한 줄: {"text": "한시방향[MASK]위치확인할것", "answer": "23척"}

  python make_masks.py --data data.jsonl --out masked.jsonl --copies 5 --max-span 5
  python make_masks.py --data data.jsonl --out masked.jsonl --copies 5 --append   # 새 조합을 계속 추가
  python span_infill.py train --data masked.jsonl --out out

--seed를 주지 않으면 실행할 때마다 다른 데이터가 나온다. 사용한 seed를 출력하므로 다시 만들 수 있다.
"""
import argparse, json, random
from pathlib import Path

from transformers import AutoTokenizer

from span_infill import Masker, load_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--model", default="KETI-AIR/ke-t5-base", help="토큰을 나눌 토크나이저. 학습할 모델과 같게")
    p.add_argument("--text-key", default="text")
    p.add_argument("--copies", type=int, default=5, help="문장마다 새로 만들 개수")
    p.add_argument("--max-span", type=int, default=5, help="연속으로 뺄 단위 수의 최댓값 N")
    p.add_argument("--unit", choices=["token", "morph", "word"], default="token")
    p.add_argument("--seed", type=int)
    p.add_argument("--append", action="store_true", help="기존 파일 뒤에 겹치지 않는 것만 추가")
    a = p.parse_args()
    out = Path(a.out)
    if out.resolve() == Path(a.data).resolve():
        p.error("--out은 원본과 다른 파일이어야 합니다.")
    if out.exists() and not a.append:
        p.error(f"{out}가 이미 있습니다. 이어서 만들려면 --append를, 새로 만들려면 다른 이름을 쓰세요.")

    seed = a.seed if a.seed is not None else random.SystemRandom().randrange(2**32)
    rng = random.Random(seed)
    masker = Masker(AutoTokenizer.from_pretrained(a.model), a.unit, a.max_span)
    texts = [t for t, ans in load_rows(a.data, a.text_key) if ans is None]
    seen = set(load_rows(out, "text")) if out.exists() else set()

    new, short, full = [], 0, 0
    for text in texts:
        if len(masker.units(text)) < 2:
            short += 1
            continue
        made = 0
        for _ in range(a.copies * 10):    # 짧은 문장은 만들 수 있는 조합이 적으므로 시도 횟수를 제한
            if made == a.copies:
                break
            pair = masker.mask_once(text, rng)
            if pair not in seen:
                seen.add(pair); new.append(pair); made += 1
        full += made < a.copies
    rng.shuffle(new)
    with open(out, "a", encoding="utf-8") as f:
        for text, ans in new:
            f.write(json.dumps({"text": text, "answer": ans}, ensure_ascii=False) + "\n")

    print(f"원문 {len(texts)}개에서 {len(new)}개를 새로 만들었습니다. 전체 {len(seen)}개, seed={seed}")
    if short:
        print(f"너무 짧아 가릴 수 없는 문장 {short}개는 뺐습니다.")
    if full:
        print(f"문장 {full}개는 새 조합이 부족해 {a.copies}개보다 적게 만들었습니다.")


if __name__ == "__main__":
    main()
