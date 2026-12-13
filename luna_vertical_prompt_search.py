"""Tune a separate Luna prompt per vertical using the extended round's caches."""
import argparse
import json
from pathlib import Path
from statistics import mean

from luna_prompt_search import evaluate, load_agent, propose, save_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cached_predictions(path, rows):
    prices = dict(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    return [prices[row["chat_id"]] for row in rows]


def exact_f1(rows, prices):
    targets = [row["target"] for row in rows]
    predicted = sum(price != "NONE" for price in prices)
    expected = sum(target != "NONE" for target in targets)
    correct = sum(price != "NONE" and price == target for price, target in zip(prices, targets))
    return 2 * correct / (predicted + expected) if predicted + expected else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path, help="Закрытая папка расширенного раунда Luna")
    parser.add_argument("workdir", type=Path, help="Закрытая папка нового эксперимента")
    args = parser.parse_args()
    previous, workdir = args.previous, args.workdir
    workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    agent = load_agent(Path(__file__).with_name("agent.ipynb"))
    agent["require_codex_chatgpt"]()
    agent["score_agent"] = exact_f1
    result = read_json(previous / "result.json")
    incumbent = read_json(previous / "incumbent.json")["prompt"]
    if result["winner"] != "incumbent" or result["prompt"] != incumbent:
        raise ValueError("Кэш Val должен относиться к общему промпту incumbent")

    samples = read_json(previous / "samples.json")
    val_cache = previous / "val-winner.jsonl"
    val_ids = {json.loads(line)[0] for line in val_cache.read_text(encoding="utf-8").splitlines()}
    validation = [row for row in read_json(previous / "validation.json") if row["chat_id"] in val_ids]
    if len(validation) != len(val_ids):
        raise ValueError("Кэш Val не соответствует выборке")

    scores = {}
    prompts = {}
    for vertical in agent["VERTICALS"]:
        print(f"Вертикаль {vertical}", flush=True)
        folder = workdir / vertical
        folder.mkdir(exist_ok=True)
        inspect = [row for row in samples["inspect"] if row["vertical"] == vertical]
        select = [row for row in samples["select"] if row["vertical"] == vertical]
        errors = cached_predictions(previous / "inspect-incumbent.jsonl", inspect)
        common_f1 = exact_f1(select, cached_predictions(previous / "select-incumbent.jsonl", select))
        revised = incumbent
        proposal_path = folder / "proposals.json"
        if any(price != row["target"] for price, row in zip(errors, inspect)):
            if not proposal_path.exists():
                scope = f"\n\nРазбирай только задачи вертикали {vertical}."
                save_json(proposal_path, propose(agent, inspect, errors, incumbent + scope))
            proposal = read_json(proposal_path)
            revised = (
                agent["PROMPT"]
                + f"\n\nДополнительные правила для вертикали {vertical}:\n" + proposal["rules"]
                + "\n\nСинтетические примеры:\n" + proposal["synthetic_examples"]
            )
        new_f1 = common_f1
        if revised != incumbent:
            new_f1, _ = evaluate(agent, select, revised, folder / "select-vertical.jsonl")
        prompts[vertical] = revised if new_f1 > common_f1 else incumbent
        scores[vertical] = {
            "select_common": common_f1,
            "select_vertical": new_f1,
            "selected": "vertical" if new_f1 > common_f1 else "common",
        }
        print(f"{vertical} Train: общий {common_f1:.4f}, отдельный {new_f1:.4f}", flush=True)

    save_json(workdir / "selected-prompts.json", prompts)
    for vertical, prompt in prompts.items():
        rows = [row for row in validation if row["vertical"] == vertical]
        common_f1 = exact_f1(rows, cached_predictions(val_cache, rows))
        selected_f1 = common_f1
        if prompt != incumbent:
            selected_f1, _ = evaluate(agent, rows, prompt, workdir / vertical / "val-selected.jsonl")
        scores[vertical].update(val_n=len(rows), val_common=common_f1, val_selected=selected_f1)
        print(f"{vertical} Val: общий {common_f1:.4f}, выбранный {selected_f1:.4f}", flush=True)
    result = {
        "verticals": scores,
        "val_common": mean(score["val_common"] for score in scores.values()),
        "val_selected": mean(score["val_selected"] for score in scores.values()),
    }
    save_json(workdir / "result.json", result)
    print(f"Макро-F1 Val: общий {result['val_common']:.4f}, выбранный {result['val_selected']:.4f}")
    print("ЭКСПЕРИМЕНТ ЗАВЕРШЁН", flush=True)


if __name__ == "__main__":
    main()
