from __future__ import annotations

import json
import socket
import time
from urllib import error, request


ALLOWED_LABELS = {"correct", "incorrect", "insufficient"}


def run_llm_method(samples: list[dict], api_config: dict) -> list[dict]:
    predictions = []
    for index, sample in enumerate(samples, start=1):
        start_time = time.perf_counter()
        prompt = build_llm_prompt(sample["claim"])
        result = call_deepseek(prompt, api_config)
        elapsed_time = time.perf_counter() - start_time

        print(f"[LLM] {index}/{len(samples)} 用时 {elapsed_time:.2f} 秒")

        predictions.append(
            {
                "id": sample["id"],
                "claim": sample["claim"],
                "gold_label": sample["gold_label"],
                "pred_label": result["label"],
                "method": "llm",
                "reason": result["reason"],
                "retrieved_evidence": [],
                "elapsed_time": elapsed_time,
                "raw_output": result["raw_output"],
            }
        )
    return predictions


def build_llm_prompt(claim: str) -> str:
    return f"""
你是一个事实校验系统。请基于你已有的百科知识进行事实判断。

任务：
给定一条陈述，请判断它属于以下哪一种标签：
1. correct：陈述正确
2. incorrect：陈述错误
3. insufficient：信息不足，无法判断

要求：
1. 只输出 JSON
2. 不要输出额外解释
3. 输出格式必须是：
{{"label":"correct|incorrect|insufficient","reason":"一句简短中文理由"}}

待判断陈述：
{claim}
""".strip()


def call_deepseek(prompt: str, api_config: dict) -> dict:
    api_key = api_config.get("api_key", "").strip()
    if not api_key:
        raise ValueError("请先在 config.py 的 API_CONFIG['api_key'] 中填写你的 DeepSeek API Key。")

    payload = {
        "model": api_config["model_name"],
        "temperature": api_config.get("temperature", 0.0),
        "messages": [
            {
                "role": "system",
                "content": "你是一个严谨的事实校验助手，只能输出合法 JSON。",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
    }

    body = json.dumps(payload).encode("utf-8")
    endpoint = api_config["base_url"].rstrip("/") + "/chat/completions"
    req = request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    timeout = int(api_config.get("timeout", 60))
    retries = int(api_config.get("request_retries", 2))
    retry_backoff = float(api_config.get("retry_backoff", 2.0))
    parse_retries = int(api_config.get("parse_retries", 1))
    last_error: Exception | None = None

    for attempt in range(1, retries + 2):
        try:
            with request.urlopen(req, timeout=timeout) as response:
                response_body = response.read().decode("utf-8")
            data = json.loads(response_body)
            raw_output = data["choices"][0]["message"]["content"]

            for parse_attempt in range(1, parse_retries + 2):
                try:
                    parsed = parse_model_output(raw_output)
                    parsed["raw_output"] = raw_output
                    return parsed
                except ValueError as exc:
                    last_error = exc
                    if parse_attempt > parse_retries:
                        raise
                    print(
                        f"[LLM] 模型输出 JSON 解析失败，第 {parse_attempt} 次重试当前样本。"
                    )
                    with request.urlopen(req, timeout=timeout) as retry_response:
                        retry_body = retry_response.read().decode("utf-8")
                    retry_data = json.loads(retry_body)
                    raw_output = retry_data["choices"][0]["message"]["content"]
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"DeepSeek API 请求失败：HTTP {exc.code}，{detail}") from exc
        except (error.URLError, socket.timeout, TimeoutError) as exc:
            last_error = exc
            if attempt > retries:
                break
            wait_seconds = retry_backoff * attempt
            print(
                f"[LLM] 第 {attempt} 次请求失败：{exc}。"
                f"{wait_seconds:.1f} 秒后重试。"
            )
            time.sleep(wait_seconds)

    raise RuntimeError(f"无法稳定连接 DeepSeek API，最后一次错误：{last_error}") from last_error


def parse_model_output(raw_output: str) -> dict:
    text = raw_output.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
        if text.startswith("json"):
            text = text[4:].strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"模型输出不是合法 JSON：{raw_output}") from exc

    label = str(data.get("label", "")).strip().lower()
    reason = str(data.get("reason", "")).strip()

    if label not in ALLOWED_LABELS:
        raise ValueError(f"模型输出标签不合法：{label}")

    return {
        "label": label,
        "reason": reason,
    }