"""Export Stepik predictions from the fixed mix of Luna prompts."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
from subprocess import TimeoutExpired

from luna_prompt_search import evaluate, load_agent
from luna_vertical_prompt_search import read_json


def build_prompts(agent, common_result, vertical_run):
    prompts = dict.fromkeys(agent["VERTICALS"], read_json(common_result)["prompt"])
    for vertical in ("Goods", "Transport"):
        proposal = read_json(vertical_run / vertical / "proposals.json")
        prompts[vertical] = (
            agent["PROMPT"]
            + f"\n\nДополнительные правила для вертикали {vertical}:\n" + proposal["rules"]
            + "\n\nСинтетические примеры:\n" + proposal["synthetic_examples"]
        )
    return prompts


def write_answer(path, rows, prices):
    ids = [row["chat_id"] for row in rows]
    if set(prices) != set(ids) or len(prices) != len(ids):
        raise ValueError("Предсказания должны покрывать каждый chat_id ровно один раз")
    for row in rows:
        price = prices[row["chat_id"]]
        if price == "NONE":
            continue
        if not price or not any(price in msg["text"] for msg in json.loads(row["payload"])):
            raise ValueError("Некорректный фрагмент цены")

    pending = path.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((chat_id, prices[chat_id]) for chat_id in ids)
    with pending.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        if next(reader) != ["chat_id", "target_price"] or list(reader) != [
            [chat_id, prices[chat_id]] for chat_id in ids
        ]:
            raise ValueError("Ошибка проверки сохранённого CSV")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("common_result", type=Path)
    parser.add_argument("vertical_run", type=Path)
    parser.add_argument("workdir", type=Path)
    args = parser.parse_args()
    agent = load_agent(Path(__file__).with_name("agent.ipynb"))
    agent["require_codex_chatgpt"]()
    rows = agent["read_rows"]("test.csv")
    prompts = build_prompts(agent, args.common_result, args.vertical_run)
    if {row["vertical"] for row in rows} != set(prompts):
        raise ValueError("Промпты не покрывают вертикали Test")

    workdir = args.workdir
    workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = (workdir / "run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Разметка уже запущена для этой папки")
    manifest = workdir / "prompts.json"
    if manifest.exists():
        if read_json(manifest) != prompts:
            raise ValueError("Сохранённые ответы получены с другими промптами")
    else:
        manifest.write_text(json.dumps(prompts, ensure_ascii=False, indent=2), encoding="utf-8")

    predict = agent["predict_codex"]

    def retry_prediction(row, instructions):
        for attempt in range(3):
            try:
                return predict(row, instructions)
            except TimeoutExpired:
                if attempt == 2:
                    raise
                print(f"Повтор запроса после тайм-аута ({attempt + 1}/2)", flush=True)
            except RuntimeError as error:
                if str(error) != "В прогоне обнаружен вызов инструмента" or attempt == 2:
                    raise
                print(f"Повтор запроса после отклонения ответа с вызовом инструмента ({attempt + 1}/2)", flush=True)

    agent["predict_codex"] = retry_prediction
    agent["score_agent"] = lambda rows, prices: None
    print(f"Test: {len(rows)} диалогов", flush=True)
    prices = {}
    for vertical, prompt in prompts.items():
        subset = [row for row in rows if row["vertical"] == vertical]
        print(f"{vertical} · {'отдельный' if vertical in ('Goods', 'Transport') else 'общий'} промпт", flush=True)
        _, predictions = evaluate(agent, subset, prompt, workdir / f"test-{vertical}.jsonl", workers=4)
        prices.update((row["chat_id"], price) for row, price in zip(subset, predictions))
    answer = workdir / "answer.csv"
    write_answer(answer, rows, prices)
    print(f"ПРОГОН ЗАВЕРШЁН · {len(rows)} строк · {answer}", flush=True)


if __name__ == "__main__":
    main()
