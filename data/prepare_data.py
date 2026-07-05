import json
import os
import random
from collections import Counter


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
CLEANED_TRAIN_DIR = os.path.join(ROOT_DIR, "cleaned_train")

BINARY_INPUT_PATH = os.path.join(CLEANED_TRAIN_DIR, "binary_train_dedup.json")
TAXONOMY_INPUT_PATH = os.path.join(CLEANED_TRAIN_DIR, "taxonomy_train_balanced.json")

PROCESSED_BINARY_DIR = os.path.join(ROOT_DIR, "processed_binary")
PROCESSED_TAXONOMY_DIR = os.path.join(ROOT_DIR, "processed_taxonomy")

VAL_RATIO = 0.2
RANDOM_SEED = 42


def load_json(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} is not a JSON list.")
    return data


def normalize_rows(raw_data: list[dict]) -> list[dict]:
    return [
        {
            "instruction": (item.get("instruction") or "").strip(),
            "input": "",
            "output": (item.get("output") or "").strip(),
        }
        for item in raw_data
    ]


def split_rows(rows: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    shuffled = list(rows)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    val_size = int(len(shuffled) * VAL_RATIO)
    val_rows = shuffled[:val_size]
    train_rows = shuffled[val_size:]
    return train_rows, val_rows


def save_split(train_rows: list[dict], val_rows: list[dict], output_dir: str) -> tuple[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "train.json")
    val_path = os.path.join(output_dir, "val.json")

    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_rows, f, ensure_ascii=False, indent=2)
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val_rows, f, ensure_ascii=False, indent=2)

    return train_path, val_path


def summarize_outputs(rows: list[dict]) -> dict[str, int]:
    outputs = Counter(row["output"] for row in rows)
    if len(outputs) <= 10:
        return dict(outputs)
    return {"unique_output_values": len(outputs)}


def prepare_dataset(input_path: str, output_dir: str, dataset_name: str, seed: int) -> None:
    raw_data = load_json(input_path)
    processed_rows = normalize_rows(raw_data)
    train_rows, val_rows = split_rows(processed_rows, seed=seed)
    train_path, val_path = save_split(train_rows, val_rows, output_dir)

    print(f"[{dataset_name}] 数据处理完成")
    print(f"[{dataset_name}] 输入文件: {input_path}")
    print(f"[{dataset_name}] 原始总量: {len(raw_data)}")
    print(f"[{dataset_name}] 训练集数量: {len(train_rows)}")
    print(f"[{dataset_name}] 验证集数量: {len(val_rows)}")
    print(f"[{dataset_name}] 训练集输出概览: {summarize_outputs(train_rows)}")
    print(f"[{dataset_name}] 验证集输出概览: {summarize_outputs(val_rows)}")
    print(f"[{dataset_name}] 已保存至: {train_path} 和 {val_path}\n")


def main() -> None:
    prepare_dataset(
        input_path=BINARY_INPUT_PATH,
        output_dir=PROCESSED_BINARY_DIR,
        dataset_name="binary",
        seed=RANDOM_SEED,
    )
    prepare_dataset(
        input_path=TAXONOMY_INPUT_PATH,
        output_dir=PROCESSED_TAXONOMY_DIR,
        dataset_name="taxonomy",
        seed=RANDOM_SEED,
    )


if __name__ == "__main__":
    main()
