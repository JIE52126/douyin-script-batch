#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
短视频文案批量生成器 / Douyin script batch generator

给一批产品名（CSV），批量生成抖音标题 + 口播稿，输出 CSV 和 Markdown。

依赖：只用 Python 标准库，零第三方包。
支持后端：
  - ollama   本地 Ollama（免费，默认 http://localhost:11434，模型 qwen3:4b）
  - deepseek DeepSeek 开放平台（需 DEEPSEEK_API_KEY 环境变量）
  - openai   任意 OpenAI 兼容接口（需 OPENAI_API_KEY / OPENAI_BASE_URL）

用法示例：
  python3 batch_gen.py -i sample_products.csv
  python3 batch_gen.py -i 产品.csv --backend deepseek --limit 5
  python3 batch_gen.py -i 产品.csv --style 反差 --outdir 结果
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

STYLES = {
    "干货": "以实用干货为主，讲清楚一个具体问题怎么解决，不用夸张语气。",
    "反差": "用反差和反转制造记忆点，前面先立一个常见误解，后面用事实打脸。",
    "价格钩子": "开头直接点出价格或性价比，用具体数字吸引停留，语气像一线销售的实话。",
    "口语": "像跟客户面对面聊天，短句，少书面词，可以带一点口头禅。",
}

PROMPT_TMPL = """你是一名做{industry}的短视频编导。

产品：{product}
补充信息：{extra}
风格要求：{style_desc}

请输出严格符合下面格式的内容，不要任何解释、不要多余的空行：

标题1：<20 字以内，带钩子>
标题2：<20 字以内，另一个角度>
标题3：<20 字以内，提问式>
口播稿：<120 到 180 字，第一人称，口语化，开头 3 秒必须让人有理由继续看，结尾给一句行动建议>
标签：<5 个话题标签，用空格分隔，每个以 # 开头>
"""


def call_ollama(prompt, model, host, timeout):
    url = host.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.8, "num_predict": 600},
    }
    data = _post_json(url, payload, {}, timeout)
    return (data.get("message") or {}).get("content", "")


def call_openai_compatible(prompt, model, base_url, api_key, timeout):
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.8,
        "max_tokens": 800,
        "stream": False,
    }
    headers = {"Authorization": "Bearer " + api_key}
    data = _post_json(url, payload, headers, timeout)
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("接口返回为空：" + json.dumps(data, ensure_ascii=False)[:300])
    return (choices[0].get("message") or {}).get("content", "")


def _post_json(url, payload, headers, timeout):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in headers.items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_output(text):
    """把模型输出切成 标题/口播稿/标签 三块。

    小模型经常把几段挤在同一行，这里先按“标签：”切行再解析，容错优先。
    完全对不上格式时，整段塞进口播稿，不至于丢内容。
    """
    result = {"titles": ["", "", ""], "script": "", "tags": ""}
    if not text:
        return result

    normalized = text
    normalized = re.sub(r"[ \t]*标题\s*([123１-３])\s*[:：]\s*", r"\n标题\1：", normalized)
    normalized = re.sub(r"[ \t]*口播稿?\s*[:：]\s*", r"\n口播稿：", normalized)
    normalized = re.sub(r"[ \t]*(?:标签|话题)\s*[:：]\s*", r"\n标签：", normalized)
    normalized = re.sub(r"(#\w+\u4e00-\u9fa5]+)\s+(?=标题\s*[123１-３])", r"\1\n", normalized)

    section = None
    for raw in normalized.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^标题\s*([123１-３])\s*[:：]\s*(.*)$", line)
        if m:
            section = "title"
            idx = "123".index("1" if m.group(1) in "1１" else ("2" if m.group(1) in "2２" else "3"))
            result["titles"][idx] = m.group(2).strip()
            continue
        if re.match(r"^口播稿?\s*[:：]", line):
            section = "script"
            result["script"] = re.sub(r"^口播稿?\s*[:：]\s*", "", line).strip()
            continue
        if re.match(r"^(标签|话题)\s*[:：]", line):
            section = "tags"
            result["tags"] = re.sub(r"^(标签|话题)\s*[:：]\s*", "", line).strip()
            continue
        if section == "script":
            result["script"] = (result["script"] + " " + line).strip()
        elif section == "tags":
            result["tags"] = (result["tags"] + " " + line).strip()

    if not result["script"]:
        result["script"] = " ".join(l.strip() for l in text.splitlines() if l.strip())

    # 标签去重并按 # 开头收口
    tags = [t for t in re.split(r"[\s,，]+", result["tags"]) if t.startswith("#")]
    deduped = []
    for t in tags:
        if t not in deduped:
            deduped.append(t)
    result["tags"] = " ".join(deduped)
    return result


def read_products(path):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise SystemExit("CSV 没有表头，第一行请写：产品,补充信息")
        product_key = None
        for name in reader.fieldnames:
            if name and name.strip() in ("产品", "产品名", "product", "名称"):
                product_key = name
                break
        if product_key is None:
            raise SystemExit("CSV 里找不到『产品』这一列，表头请写：产品,补充信息")
        for row in reader:
            product = (row.get(product_key) or "").strip()
            if not product:
                continue
            extra = ""
            for k, v in row.items():
                if k and k != product_key and v:
                    extra += "%s：%s；" % (k.strip(), v.strip())
            rows.append({"product": product, "extra": extra or "无"})
    return rows


def main():
    ap = argparse.ArgumentParser(description="短视频文案批量生成器")
    ap.add_argument("-i", "--input", required=True, help="产品 CSV 路径")
    ap.add_argument("--backend", default="ollama", choices=["ollama", "deepseek", "openai"],
                    help="模型后端，默认 ollama（本地免费）")
    ap.add_argument("--model", default=None, help="模型名，默认 ollama=qwen3:4b，deepseek=deepseek-chat")
    ap.add_argument("--host", default="http://localhost:11434", help="Ollama 地址")
    ap.add_argument("--base-url", default=None, help="OpenAI 兼容接口地址")
    ap.add_argument("--story", "--style", dest="style", default="干货", choices=list(STYLES),
                    help="文案风格，默认 干货")
    ap.add_argument("--industry", default="光伏支架", help="行业，默认 光伏支架")
    ap.add_argument("--limit", type=int, default=0, help="只生成前 N 条，0 表示全部")
    ap.add_argument("--sleep", type=float, default=0.5, help="每条之间暂停秒数，默认 0.5")
    ap.add_argument("--timeout", type=int, default=300, help="单次请求超时秒数，默认 300")
    ap.add_argument("--outdir", default="output", help="输出目录，默认 output")
    args = ap.parse_args()

    model = args.model
    if model is None:
        model = {"ollama": "qwen3:4b", "deepseek": "deepseek-chat", "openai": "gpt-4o-mini"}[args.backend]

    api_key = os.environ.get("DEEPSEEK_API_KEY" if args.backend == "deepseek" else "OPENAI_API_KEY", "")
    base_url = args.base_url or ("https://api.deepseek.com/v1" if args.backend == "deepseek"
                                 else os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    if args.backend in ("deepseek", "openai") and not api_key:
        raise SystemExit("缺少 API Key：请先 export %s=你的密钥" %
                         ("DEEPSEEK_API_KEY" if args.backend == "deepseek" else "OPENAI_API_KEY"))

    products = read_products(args.input)
    if not products:
        raise SystemExit("CSV 里没有产品行")
    if args.limit > 0:
        products = products[: args.limit]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = outdir / ("文案_%s.csv" % stamp)
    md_path = outdir / ("文案_%s.md" % stamp)

    results = []
    print("共 %d 个产品，后端 %s，模型 %s，风格 %s" % (len(products), args.backend, model, args.style))
    for idx, item in enumerate(products, 1):
        prompt = PROMPT_TMPL.format(
            industry=args.industry,
            product=item["product"],
            extra=item["extra"],
            style_desc=STYLES[args.style],
        )
        text = ""
        for attempt in range(3):
            try:
                if args.backend == "ollama":
                    text = call_ollama(prompt, model, args.host, args.timeout)
                else:
                    text = call_openai_compatible(prompt, model, base_url, api_key, args.timeout)
                break
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, RuntimeError, OSError) as e:
                print("  [%d/%d] %s 第 %d 次失败：%s" % (idx, len(products), item["product"], attempt + 1, e))
                if attempt == 2:
                    text = ""
                else:
                    time.sleep(2 + attempt * 2)
        parsed = parse_output(text) if text else {"titles": ["", "", ""], "script": "生成失败", "tags": ""}
        row = {
            "产品": item["product"],
            "标题1": parsed["titles"][0],
            "标题2": parsed["titles"][1],
            "标题3": parsed["titles"][2],
            "口播稿": parsed["script"],
            "标签": parsed["tags"],
        }
        results.append(row)
        print("  [%d/%d] %s -> %s" % (idx, len(products), item["product"],
                                      row["标题1"] or "（空）"))
        if idx < len(products):
            time.sleep(args.sleep)

    fields = ["产品", "标题1", "标题2", "标题3", "口播稿", "标签"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# 短视频文案（%s · %s 风格）\n\n" % (stamp, args.style))
        for row in results:
            f.write("## %s\n\n" % row["产品"])
            for i in (1, 2, 3):
                if row["标题%d" % i]:
                    f.write("- **标题%d**：%s\n" % (i, row["标题%d" % i]))
            f.write("\n**口播稿**：%s\n\n" % row["口播稿"])
            if row["标签"]:
                f.write("**标签**：%s\n\n" % row["标签"])
            f.write("---\n\n")

    print("\n完成：%d 条" % len(results))
    print("CSV ->", csv_path)
    print("Markdown ->", md_path)


if __name__ == "__main__":
    sys.exit(main())
