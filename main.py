from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

METHODS = [
    "llm",
    "rag",
    "rag_cot",
    "llm_judge",
    "multi_hop",
    "rag_with_selector",
    "rag_cot_with_selector",
]


def load_config(method: str):
    config_path = Path("config") / f"config_{method}.py"  # 添加 config/ 前缀
    if config_path.exists():
        print(f"加载配置文件: {config_path}")
        config_globals = {}
        exec(open(config_path).read(), config_globals)
        API_CONFIG = config_globals["API_CONFIG"]
        MAIN_CONFIG = config_globals["MAIN_CONFIG"]
        RAG_CONFIG = config_globals["RAG_CONFIG"]
    else:
        print(f"配置文件 {config_path} 不存在，使用默认配置")
        from config.config import API_CONFIG, MAIN_CONFIG, RAG_CONFIG
        MAIN_CONFIG["method"] = method
    return API_CONFIG, MAIN_CONFIG, RAG_CONFIG


def load_samples(MAIN_CONFIG) -> list[dict]:
    input_path = MAIN_CONFIG["input_path"]
    
    if "hover" in input_path.lower():
        from dataset.hover import load_hover_dataset, convert_hover_to_fever_format
        
        examples = load_hover_dataset(input_path)
        return convert_hover_to_fever_format(examples[:MAIN_CONFIG["limit"]])
    
    if MAIN_CONFIG["dataset_name"] != "fever":
        raise ValueError(f"暂不支持的数据集：{MAIN_CONFIG['dataset_name']}")

    from dataset.fever import load_fever_dataset
    examples = load_fever_dataset(input_path)
    limit = MAIN_CONFIG["limit"]
    samples = []

    for example in examples[:limit]:
        samples.append(
            {
                "id": example.example_id,
                "claim": example.claim,
                "gold_label": example.label.value if example.label else None,
                "evidence": example.evidence,
            }
        )
    return samples


def run_method(samples: list[dict], method: str, API_CONFIG, RAG_CONFIG) -> list[dict]:
    if method == "llm":
        from methods.llm import run_llm_method
        return run_llm_method(samples, API_CONFIG)
    if method == "rag":
        from methods.rag import run_rag_method
        return run_rag_method(samples, API_CONFIG, RAG_CONFIG)
    if method == "rag_cot":
        from methods.rag_cot import run_rag_cot_method
        return run_rag_cot_method(samples, API_CONFIG, RAG_CONFIG)
    if method == "llm_judge":
        from methods.llm_judge import run_llm_judge_method
        return run_llm_judge_method(samples, API_CONFIG, RAG_CONFIG)
    if method == "multi_hop":
        from methods.llm_judge import run_multi_hop_verification
        return run_multi_hop_verification(samples, API_CONFIG, RAG_CONFIG)
    if method == "rag_with_selector":
        from methods.rag_with_selector import run_rag_with_selector_method
        return run_rag_with_selector_method(samples, API_CONFIG, RAG_CONFIG)
    if method == "rag_cot_with_selector":
        from methods.rag_cot_with_selector import run_rag_cot_with_selector_method
        return run_rag_cot_with_selector_method(samples, API_CONFIG, RAG_CONFIG)

    raise ValueError(f"不支持的方法：{method}")


def resolve_prediction_output_path(method: str, MAIN_CONFIG) -> Path:
    configured_path = str(MAIN_CONFIG.get("output_path", "")).strip()
    if configured_path:
        return Path(configured_path)
    return Path("outputs") / f"{method}_predictions.json"


def resolve_time_output_path(method: str, MAIN_CONFIG) -> Path:
    configured_path = str(MAIN_CONFIG.get("time_output_path", "")).strip()
    if configured_path:
        return Path(configured_path)
    return Path("outputs") / f"{method}_time.json"


def save_predictions(predictions: list[dict], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def save_time_summary(predictions: list[dict], total_elapsed_time: float, method: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sample_times = [item.get("elapsed_time", 0.0) for item in predictions]
    summary = {
        "method": method,
        "num_samples": len(predictions),
        "total_elapsed_time": total_elapsed_time,
        "average_elapsed_time": total_elapsed_time / len(predictions) if predictions else 0.0,
        "sample_times": sample_times,
    }
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def evaluate_predictions_wrapper(predictions: list[dict], method: str) -> dict:
    from evaluation.metrics import evaluate_predictions
    
    scores = evaluate_predictions(predictions)
    
    metrics_output_path = Path("outputs") / f"{method}_metrics.json"
    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_output_path.write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")
    
    return scores, metrics_output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="运行事实验证方法")
    parser.add_argument(
        "--method", "-m", 
        type=str, 
        choices=METHODS,
        help=f"选择方法: {', '.join(METHODS)}"
    )
    parser.add_argument(
        "--limit", "-l", 
        type=int, 
        default=None,
        help="样本数量限制"
    )
    
    args = parser.parse_args()
    
    if not args.method:
        print("请选择要运行的方法：")
        for i, method in enumerate(METHODS, 1):
            print(f"{i}. {method}")
        choice = input("请输入方法编号或名称: ").strip()
        
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(METHODS):
                method = METHODS[idx]
            else:
                print("无效的编号")
                sys.exit(1)
        else:
            if choice in METHODS:
                method = choice
            else:
                print(f"无效的方法名称: {choice}")
                sys.exit(1)
    else:
        method = args.method
    
    if args.limit is None:
        limit_input = input("请输入样本数量（默认50）: ").strip()
        if limit_input.isdigit():
            limit = int(limit_input)
        else:
            limit = 50
    else:
        limit = args.limit
    
    print(f"\n{'='*60}")
    print(f"开始运行方法: {method}")
    print(f"样本数量: {limit}")
    print(f"{'='*60}")
    
    API_CONFIG, MAIN_CONFIG, RAG_CONFIG = load_config(method)
    MAIN_CONFIG["limit"] = limit
    
    samples = load_samples(MAIN_CONFIG)
    print(f"已加载 {len(samples)} 个样本")

    start_time = time.perf_counter()
    predictions = run_method(samples, method, API_CONFIG, RAG_CONFIG)
    total_elapsed_time = time.perf_counter() - start_time

    prediction_output_path = resolve_prediction_output_path(method, MAIN_CONFIG)
    save_predictions(predictions, prediction_output_path)
    
    time_output_path = resolve_time_output_path(method, MAIN_CONFIG)
    save_time_summary(predictions, total_elapsed_time, method, time_output_path)

    print(f"\n{'='*60}")
    print(f"开始评估方法: {method}")
    print(f"{'='*60}")
    scores, metrics_output_path = evaluate_predictions_wrapper(predictions, method)

    print(f"\n{'='*60}")
    print(f"方法 {method} 运行完成")
    print(f"{'='*60}")
    print(f"已处理样本数：{len(predictions)}")
    print(f"预测结果已保存到：{prediction_output_path}")
    print(f"总推理时间：{total_elapsed_time:.2f} 秒")
    if predictions:
        print(f"平均每条时间：{total_elapsed_time / len(predictions):.2f} 秒")
    else:
        print("平均每条时间：0.00 秒")
    print(f"时间统计已保存到：{time_output_path}")
    print(f"\n评估结果：")
    print(json.dumps(scores, ensure_ascii=False, indent=2))
    print(f"测评结果已保存到：{metrics_output_path}")


if __name__ == "__main__":
    main()