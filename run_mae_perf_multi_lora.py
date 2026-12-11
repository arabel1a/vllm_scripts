
import asyncio
import aiohttp
import time
import json
import random
import pandas as pd
import numpy as np
import signal
from dataclasses import dataclass
from typing import List, Dict
from transformers import AutoTokenizer

# 全局优雅退出标志，所有场景共享
GLOBAL_CANCELLED = False


# --- 配置区域 ---
@dataclass
class BenchmarkConfig:
    # API 配置
    api_url: str = "http://71.77.67.241:1995/v1/completions"
    model_name: str = "glm"
    # 随机选择模型的列表 (非空时覆盖 model_name)
    model_names: list = None

    # Excel 输入文件配置
    input_excel_file: str = "requests.xlsx"  # Excel 文件名
    input_prompt_column: str = "prompt"  # 读取 prompt 的列名
    use_excel_input: bool = False  # 是否从 Excel 读取请求（True=从Excel读取，False=自动生成）

    # 分词器路径 (可以是本地路径，也可以是 HuggingFace ID)
    tokenizer_path: str = "Qwen/Qwen2.5-32B-Instruct"

    # 核心测试参数
    concurrency: int = 4  # 并发数
    total_requests: int = 4  # 总请求数

    # Token 数量配置 (基准值，仅在 use_excel_input=False 时生效)
    input_tokens_target: int = 8000  # 期望输入的 Token 数
    output_tokens_target: int = 1000  # 期望输出的 Token 数 (即 max_tokens)

    # 浮动范围 (0.1 代表 +/- 10%，仅在 use_excel_input=False 时生效)
    input_jitter_ratio: float = 0.1
    output_jitter_ratio: float = 0.1

    temperature: float = 0.0
    timeout: int = 600


# --- 辅助类：Token 生成器 ---
class TokenController:
    def __init__(self, model_path):
        print(f"⏳ 正在加载分词器: {model_path} ...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            print("✅ 分词器加载完成")
        except Exception as e:
            print(f"❌ 分词器加载失败: {e}")
            print("⚠️ 请确保已安装 transformers 且网络通畅，或指定正确的本地路径")
            exit(1)

        # 准备一个足够长的基础文本用于切片 (重复无意义文本)
        # 使用中文和特殊符号混合，确保分词器能正常工作
        base_str = "测试人工智能性能Benchmark " * 100
        self.base_tokens = self.tokenizer.encode(base_str)

        # 如果基础文本不够长，自动倍增
        while len(self.base_tokens) < 10000:
            self.base_tokens *= 2

    def count_tokens(self, text: str) -> int:
        """统计文本的 Token 数量"""
        return len(self.tokenizer.encode(text))

    def generate_prompt(self, target_count: int) -> str:
        """生成指定 Token 数量的无语义文本"""
        # 截取指定数量的 token id
        # 注意：首尾可能会有特殊 token，这里直接截取中间部分模拟纯文本
        if target_count > len(self.base_tokens):
            # 如果还不够，临时扩展
            factor = (target_count // len(self.base_tokens)) + 2
            current_tokens = self.base_tokens * factor
        else:
            current_tokens = self.base_tokens

        selected_ids = current_tokens[:target_count]
        selected_ids[random.randint(0, len(selected_ids) - 1)] = random.randint(0, 10000)
        # 解码回字符串
        return self.tokenizer.decode(selected_ids, skip_special_tokens=True)


# --- 核心逻辑类 ---
class LLMBenchmarker:
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.token_controller = TokenController(config.tokenizer_path)
        self.results = []
        self.headers = {"Content-Type": "application/json"}
        # 全局记录所有的 decode latency 用于最后的大盘统计
        self.global_decode_latencies = []
        # Ctrl+C 优雅退出标志
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

        # 如果从 Excel 读取请求，加载 Excel 数据
        if config.use_excel_input:
            try:
                df = pd.read_excel(config.input_excel_file)
                if config.input_prompt_column not in df.columns:
                    print(f"❌ Excel 文件中找不到列 '{config.input_prompt_column}'")
                    print(f"可用列: {list(df.columns)}")
                    exit(1)
                self.prompts = df[config.input_prompt_column].tolist()
                print(f"✅ 已从 {config.input_excel_file} 读取 {len(self.prompts)} 条请求")
            except FileNotFoundError:
                print(f"❌ 找不到文件: {config.input_excel_file}")
                exit(1)
            except Exception as e:
                print(f"❌ 读取 Excel 文件失败: {e}")
                exit(1)
        else:
            self.prompts = None

    def _get_jittered_value(self, base: int, ratio: float) -> int:
        """计算带有随机抖动的值"""
        if ratio <= 0:
            return base
        delta = int(base * ratio)
        return random.randint(base - delta, base + delta)

    async def _send_request(self, session: aiohttp.ClientSession, req_id: int):
        # 1. 获取 prompt 文本
        if self.config.use_excel_input:
            # 从 Excel 中按顺序循环使用
            prompt_text = self.prompts[req_id % len(self.prompts)]
            actual_input_tokens = self.token_controller.count_tokens(prompt_text)
            current_input_tokens = actual_input_tokens  # 记录实际 Token 数
            current_max_tokens = self._get_jittered_value(
                self.config.output_tokens_target,
                self.config.output_jitter_ratio
            )
            ignore_eos = False
        else:
            # 自动生成随机长度的 prompt
            current_input_tokens = self._get_jittered_value(
                self.config.input_tokens_target,
                self.config.input_jitter_ratio
            )
            current_max_tokens = self._get_jittered_value(
                self.config.output_tokens_target,
                self.config.output_jitter_ratio
            )
            prompt_text = self.token_controller.generate_prompt(current_input_tokens)
            actual_input_tokens = current_input_tokens
            ignore_eos = True

        model = self.config.model_name
        if self.config.model_names:
            model = random.choice(self.config.model_names)

        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt_text}],
            "max_tokens": current_max_tokens,
            "temperature": self.config.temperature,
            "stream":True
        }

        # 计时变量
        start_time = time.perf_counter()
        ttft = 0.0
        decode_latencies = []  # 存储每个 token 的生成耗时
        token_count = 0
        status = "Failed"
        error_msg = ""

        last_token_time = 0.0

        try:
            async with session.post(self.config.api_url, json=payload, headers=self.headers) as response:
                if response.status != 200:
                    status = f"HTTP {response.status}"
                    error_msg = await response.text()
                else:
                    async for line in response.content:
                        line = line.strip()
                        if not line or line == b"data: [DONE]":
                            continue

                        if line.startswith(b"data: "):
                            current_time = time.perf_counter()

                            # 1. 解析 JSON 内容
                            try:
                                json_str = line.decode('utf-8').replace("data: ", "")
                                data = json.loads(json_str)
                                # 兼容 /v1/completions (text) 和 /v1/chat/completions (delta content)
                                chunk_text = data['choices'][0].get('delta', {}).get('content', '')
                                if not chunk_text:
                                    chunk_text = data['choices'][0].get('text', '')
                            except:
                                continue  # 解析失败跳过

                            if not chunk_text:
                                continue  # 有时候会有空包（例如只含 usage 信息）

                            chunk_token_ids = self.token_controller.tokenizer.encode(chunk_text)
                            n_new_tokens = len(chunk_token_ids)

                            if token_count == 0:
                                # 第一个 token：计算 TTFT
                                ttft = current_time - start_time
                                last_token_time = current_time
                            else:
                                step_latency = current_time - last_token_time
                                # 如果这一包里有 3 个 token，这 3 个 token 共花费了 step_latency
                                # 记录时，可以记 3 次平均值，或者记一次总值，取决于你的统计口径
                                # 这里我们将整个包的耗时平均分摊给这 N 个 token
                                avg_step_latency = step_latency / n_new_tokens
                                decode_latencies.extend([avg_step_latency] * n_new_tokens)
                                last_token_time = current_time

                            token_count += n_new_tokens

                    status = "Success"

        except Exception as e:
            status = "Error"
            error_msg = str(e)

        total_time = time.perf_counter() - start_time

        # 计算单次请求的统计
        req_avg_decode = np.mean(decode_latencies) if decode_latencies else 0
        req_p90_decode = np.percentile(decode_latencies, 90) if decode_latencies else 0

        # 收集到全局
        if decode_latencies:
            self.global_decode_latencies.extend(decode_latencies)

        result = {
            "Request_ID": req_id,
            "Status": status,
            "Input_Tokens": actual_input_tokens,  # 实际输入 Token 数
            "Target_Max_Tokens": current_max_tokens,
            "Actual_Output_Tokens": token_count,
            "Total_Time_s": round(total_time, 4),
            "TTFT_s": round(ttft, 4),
            "Avg_Decode_s": round(req_avg_decode, 5),
            "P90_Decode_s": round(req_p90_decode, 5),
            "Decode_Detail": decode_latencies,
            "TPS": round(token_count / total_time, 2) if total_time > 0 else 0,
            "Error": error_msg,
            "Prompt_Snippet": prompt_text[:100] + "..." if len(prompt_text) > 100 else prompt_text
        }

        # 打印简略日志
        if status == "Success":
            print(
                f"[Req {req_id:02d}] TTFT: {result['TTFT_s']}s | InTokens: {actual_input_tokens} | OutTokens: {token_count} | AvgDecode: {result['Avg_Decode_s'] * 1000:.1f}ms | P90: {result['P90_Decode_s'] * 1000:.1f}ms")
        else:
            print(f"[Req {req_id:02d}] ❌ {status}")

        return result

    async def run(self):
        if self.config.use_excel_input:
            print(f"🚀 开始压测: 并发={self.config.concurrency}, 总请求={self.config.total_requests}")
            print(f"📄 从 Excel 读取请求: {self.config.input_excel_file} (列: {self.config.input_prompt_column})")
            print(f"📝 已加载 {len(self.prompts)} 条 prompt，将循环使用")
        else:
            print(f"🚀 开始压测: 并发={self.config.concurrency}, 总请求={self.config.total_requests}")
            print(f"📝 输入Token目标: {self.config.input_tokens_target} (±{self.config.input_jitter_ratio * 100}%)")
            print(f"📝 输出Token目标: {self.config.output_tokens_target} (±{self.config.output_jitter_ratio * 100}%)")

        semaphore = asyncio.Semaphore(self.config.concurrency)
        pending = set()

        timeout = aiohttp.ClientTimeout(total=self.config.timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async def worker(req_id):
                async with semaphore:
                    return await self._send_request(session, req_id)

            next_req_id = 1
            # 初始下发 concurrency 个任务
            for i in range(self.config.concurrency):
                if next_req_id <= self.config.total_requests:
                    t = asyncio.create_task(worker(next_req_id))
                    pending.add(t)
                    next_req_id += 1

            while pending:
                if self.cancelled:
                    # 取消所有 pending tasks
                    for t in pending:
                        t.cancel()
                    # 等待被取消的任务完成（会抛 CancelledError，忽略）
                    await asyncio.gather(*pending, return_exceptions=True)
                    break
                # 等待任意一个完成
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    try:
                        result = task.result()
                    except asyncio.CancelledError:
                        result = {"Request_ID": 0, "Status": "Cancelled", "Error": "Cancelled"}
                    self.results.append(result)
                # 补发新任务，直到发完
                if not self.cancelled:
                    while len(pending) < self.config.concurrency and next_req_id <= self.config.total_requests:
                        t = asyncio.create_task(worker(next_req_id))
                        pending.add(t)
                        next_req_id += 1
                # 如果没有 pending 了且还有任务没发完，补发
                if not pending and next_req_id <= self.config.total_requests:
                    t = asyncio.create_task(worker(next_req_id))
                    pending.add(t)
                    next_req_id += 1

    def print_stats_and_save(self, filename="result.xlsx", summary_filename="summary.xlsx"):
        if not self.results:
            return

        df = pd.DataFrame(self.results)
        success_df = df[df["Status"] == "Success"]

        print("\n" + "=" * 50)
        print("📊 全局性能统计报告")
        print("=" * 50)

        if success_df.empty:
            print("❌ 所有请求均失败，无法生成统计。")
            df.to_excel(filename, index=False)
            return

        # 1. 基础统计
        total_reqs = len(df)
        success_rate = (len(success_df) / total_reqs) * 100
        avg_ttft = success_df["TTFT_s"].mean()
        median_ttft = success_df["TTFT_s"].median()
        avg_tps = success_df["TPS"].mean()
        avg_input_tokens = success_df["Input_Tokens"].mean()

        # 2. 端到端回答时长统计
        total_times = success_df["Total_Time_s"].values
        e2e_avg = float(np.mean(total_times))
        e2e_p90 = float(np.percentile(total_times, 90))
        e2e_p99 = float(np.percentile(total_times, 99))

        print(f"请求总数: {total_reqs}")
        print(f"成功率  : {success_rate:.2f}%")
        print(f"平均 TPS: {avg_tps:.2f}")
        print(f"平均 TTFT (首字): {avg_ttft:.4f} s")
        print(f"平均 TTFp50: {median_ttft:.4f} s")
        print(f"平均输入 Token 数: {avg_input_tokens:.0f}")
        print(f"端到端回答时长 (Avg): {e2e_avg:.4f} s")
        print(f"端到端回答时长 (P90): {e2e_p90:.4f} s")
        print(f"端到端回答时长 (P99): {e2e_p99:.4f} s")

        # 3. Decode Latency 详细分布 (基于所有生成的 Token)
        latencies_ms = None
        if self.global_decode_latencies:
            latencies_ms = np.array(self.global_decode_latencies) * 1000
            print("-" * 30)
            print("⚡ Decode Latency 分布 (每 Token 生成耗时)")
            print("-" * 30)
            print(f"样本总数 (Tokens): {len(latencies_ms)}")
            print(f"Avg (平均): {np.mean(latencies_ms):.2f} ms")
            print(f"Min (最小): {np.min(latencies_ms):.2f} ms")
            print(f"Max (最大): {np.max(latencies_ms):.2f} ms")
            print(f"P50 (中位): {np.percentile(latencies_ms, 50):.2f} ms")
            print(f"P90 (90%):  {np.percentile(latencies_ms, 90):.2f} ms")
            print(f"P95 (95%):  {np.percentile(latencies_ms, 95):.2f} ms")
            print(f"P99 (99%):  {np.percentile(latencies_ms, 99):.2f} ms")

        # 保存详细数据到 Excel
        with pd.ExcelWriter(filename) as writer:
            df.to_excel(writer, sheet_name="Raw Data", index=False)

        # 保存独立 Summary 文件
        summary_rows = [
            ("请求总数", total_reqs),
            ("成功数", len(success_df)),
            ("失败数", total_reqs - len(success_df)),
            ("成功率 (%)", round(success_rate, 2)),
            ("平均 TPS", round(avg_tps, 2)),
            ("平均 TTFT (s)", round(avg_ttft, 4)),
            ("平均输入 Token 数", round(avg_input_tokens, 0)),
            ("端到端回答时长 - Avg (s)", round(e2e_avg, 4)),
            ("端到端回答时长 - P90 (s)", round(e2e_p90, 4)),
            ("端到端回答时长 - P99 (s)", round(e2e_p99, 4)),
        ]
        if latencies_ms is not None:
            summary_rows += [
                ("Decode Latency - Avg (ms)", round(float(np.mean(latencies_ms)), 2)),
                ("Decode Latency - P50 (ms)", round(float(np.percentile(latencies_ms, 50)), 2)),
                ("Decode Latency - P90 (ms)", round(float(np.percentile(latencies_ms, 90)), 2)),
                ("Decode Latency - P95 (ms)", round(float(np.percentile(latencies_ms, 95)), 2)),
                ("Decode Latency - P99 (ms)", round(float(np.percentile(latencies_ms, 99)), 2)),
            ]
        summary_df = pd.DataFrame(summary_rows, columns=["Metric", "Value"])
        summary_df.to_excel(summary_filename, index=False)

        print("=" * 50)
        print(f"📂 详细结果已写入: {filename}")
        print(f"📂 统计摘要已写入: {summary_filename}")


if __name__ == "__main__":
    import signal, os

    # 定义所有测试配置
    test_configurations = [
        {
            "name": "ds_con8_in8k_out4k",
            "concurrency": 8,
            "input_tokens_target": 8192,
            "output_tokens_target": 4096
        }
    ]

    # 循环执行每个测试配置
    for test in test_configurations:
        if GLOBAL_CANCELLED:
            print("⚠️  全局中断退出，停止剩余场景。")
            break
        print(f"\n{'='*50}")
        print(f"🚀 开始测试配置: {test['name']}")
        print(f"📌 并发数: {test['concurrency']}")
        print(f"📌 输入目标Token数: {test['input_tokens_target']}")
        print(f"📌 输出目标Token数: {test['output_tokens_target']}")
        print(f"{'='*50}\n")

        config = BenchmarkConfig(
            api_url = "http://localhost:1995/v1/chat/completions",
            model_names=["lora-adapter1", "lora-adapter2", "lora-adapter3"],
            # model_names=["lora-adapter1"],
            # model_names=["ds"],
            tokenizer_path="/data/models/DeepSeek-V4-Flash-0731-w8a8",

            # Excel 输入配置
            use_excel_input=False,  # True：从Excel读取请求，False：自动生成随机prompt
            input_prompt_column="模型输入",  # 读取 prompt 的列名

            concurrency=test['concurrency'],  # 并发数
            total_requests=test['concurrency'] * 40,  # 总测试条数

            # 以下参数仅在 use_excel_input=False 时生效
            input_tokens_target=test['input_tokens_target'],  # 输入Token数
            output_tokens_target=test['output_tokens_target'],  # 输出Token数

            # 波动范围
            input_jitter_ratio=0.03,
            output_jitter_ratio=0.05,
            temperature=0.0
        )

        bencher = LLMBenchmarker(config)

        def handle_sigint(signum, frame):
            global GLOBAL_CANCELLED
            print("\n⚠️  接收到 Ctrl+C，正在优雅退出...")
            GLOBAL_CANCELLED = True
            bencher.cancel()

        old_handler = signal.signal(signal.SIGINT, handle_sigint)

        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(bencher.run())
        except (KeyboardInterrupt, asyncio.CancelledError):
            print("\n⚠️  正在取消中...")
            GLOBAL_CANCELLED = True
            bencher.cancel()
        finally:
            signal.signal(signal.SIGINT, old_handler)
            try:
                pending = asyncio.all_tasks(loop)
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass

        # 保存结果到单独的文件
        output_filename = f"results_{test['name']}.xlsx"
        summary_filename = f"summary_{test['name']}.xlsx"
        bencher.print_stats_and_save(output_filename, summary_filename)
