"""Tune a separate Luna prompt per vertical using the extended round's caches."""
import argparse
import json
from pathlib import Path
from random import Random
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


def inspection_sample(agent, previous, workdir, size):
    samples = read_json(previous / "samples.json")
    original = samples["inspect"]
    verticals = agent["VERTICALS"]
    counts = {v: sum(row["vertical"] == v for row in original) for v in verticals}
    if set(counts.values()) == {size}:
        return original
    if size < max(counts.values()):
        raise ValueError("Размер разбора меньше исходной выборки")

    path = workdir / "inspection-sample.json"
    if path.exists():
        sample = read_json(path)
        if any(sum(row["vertical"] == v for row in sample) != size for v in verticals):
            raise ValueError("Размер сохранённой выборки не совпадает с заданным")
        return sample

    excluded = original + samples["select"] + agent["read_rows"]("val.csv") + agent["read_rows"]("test.csv")
    ids = {row["chat_id"] for row in excluded}
    payloads = {row["payload"] for row in excluded}
    pools = {v: [] for v in verticals}
    for row in agent["read_rows"]("train.csv"):
        if row["chat_id"] in ids or row["payload"] in payloads:
            continue
        pools[row["vertical"]].append(row)
        ids.add(row["chat_id"])
        payloads.add(row["payload"])
    rng = Random(42)
    sample = original + [row for v in verticals for row in rng.sample(pools[v], size - counts[v])]
    save_json(path, sample)
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path, help="Закрытая папка расширенного раунда Luna")
    parser.add_argument("workdir", type=Path, help="Закрытая папка нового эксперимента")
    parser.add_argument("--inspect-per-vertical", type=int, default=100)
    parser.add_argument("--prepare-only", action="store_true", help="Подготовить выборку без запросов к Luna")
    args = parser.parse_args()
    previous, workdir = args.previous, args.workdir
    workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    agent = load_agent(Path(__file__).with_name("agent.ipynb"))
    agent["score_agent"] = exact_f1
    result = read_json(previous / "result.json")
    incumbent = read_json(previous / "incumbent.json")["prompt"]
    if result["winner"] != "incumbent" or result["prompt"] != incumbent:
        raise ValueError("Кэш Val должен относиться к общему промпту incumbent")

    samples = read_json(previous / "samples.json")
    inspection = inspection_sample(agent, previous, workdir, args.inspect_per_vertical)
    if args.prepare_only:
        print(f"Подготовлено к разбору: {len(inspection)} диалогов")
        return
    agent["require_codex_chatgpt"]()
    inspect_cache = previous / "inspect-incumbent.jsonl"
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
        inspect = [row for row in inspection if row["vertical"] == vertical]
        select = [row for row in samples["select"] if row["vertical"] == vertical]
        if len(inspection) == len(samples["inspect"]):
            predictions = cached_predictions(inspect_cache, inspect)
        else:
            extended_cache = folder / "inspect-common.jsonl"
            if not extended_cache.exists():
                original = [row for row in samples["inspect"] if row["vertical"] == vertical]
                prices = cached_predictions(inspect_cache, original)
                extended_cache.write_text(
                    "".join(json.dumps([row["chat_id"], price], ensure_ascii=False) + "\n"
                            for row, price in zip(original, prices)),
                    encoding="utf-8",
                )
            inspect_f1, predictions = evaluate(agent, inspect, incumbent, extended_cache)
            print(f"{vertical} Train, выборка разбора: общий {inspect_f1:.4f}", flush=True)
        error_count = sum(price != row["target"] for price, row in zip(predictions, inspect))
        common_f1 = exact_f1(select, cached_predictions(previous / "select-incumbent.jsonl", select))
        revised = incumbent
        proposal_path = folder / "proposals.json"
        if error_count:
            if not proposal_path.exists():
                scope = f"\n\nРазбирай только задачи вертикали {vertical}."
                max_errors = error_count if len(inspection) > len(samples["inspect"]) else 24
                save_json(proposal_path, propose(agent, inspect, predictions, incumbent + scope, max_errors))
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
            "inspect_n": len(inspect),
            "inspect_errors": error_count,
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
