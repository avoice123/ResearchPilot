import os
import json
from functools import lru_cache

from openai import OpenAI

from config import get_settings
from models import Experiment

# Bypass local VPN/system proxy for DashScope (Aliyun China API)
_no_proxy = "dashscope.aliyuncs.com,aliyuncs.com,.aliyuncs.com,aliyun.com,.aliyun.com,localhost,127.0.0.1"
os.environ["NO_PROXY"] = (_no_proxy + ("," + os.environ["NO_PROXY"] if os.environ.get("NO_PROXY") else ""))
os.environ["no_proxy"] = os.environ["NO_PROXY"]


class LLMConfigError(RuntimeError):
    """没有配置 DASHSCOPE_API_KEY 等导致无法创建模型客户端。"""


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    """懒加载 OpenAI 兼容客户端：第一次真正调用模型时才创建。

    之前在 import 时就创建 client，没有 Key 的环境（例如只跑数据库接口或测试）
    会在导入阶段直接报错；现在只有真正请求模型时才需要 Key。
    """
    settings = get_settings()
    if not settings.dashscope_api_key:
        raise LLMConfigError("DASHSCOPE_API_KEY 未配置，无法调用 Qwen / Embedding 服务")
    return OpenAI(
        api_key=settings.dashscope_api_key,
        base_url=settings.dashscope_base_url,
        timeout=settings.llm_timeout_seconds,
    )


def __getattr__(name):
    # 兼容旧代码 `from llm_service import client`
    if name == "client":
        return get_client()
    raise AttributeError(name)


def ask_llm(prompt: str) -> str:
    response = get_client().chat.completions.create(
        model=get_settings().llm_model,
        messages=[{"role": "system", "content": "You are an assistant for photonic reservoir computing experiments. Analyze experimental parameters and results accurately and concisely."},
                  {"role": "user", "content": prompt}
                  ]
    )
    return response.choices[0].message.content
def analyze_experiment_with_llm(experiment: Experiment) -> str:
    prompt=f"""
    实验参数:
    KF={experiment.kf}
    KINJ={experiment.kinj}
    实验结果:
    ACC_I={experiment.acc_i}
    ACC_P={experiment.acc_p}
    ACC_IQ={experiment.acc_iq}
     请分析当前这组实验结果，比较三种 readout 的表现。
    如果数据中存在值得怀疑或进一步验证的现象，请明确指出。
    不要编造当前数据无法支持的原因。
"""
    return ask_llm(prompt)

def ask_about_experiment(experiment: Experiment, question: str) -> str:
    prompt=f"""实验参数:
    KF={experiment.kf}
    KINJ={experiment.kinj}
    实验结果:
    ACC_I={experiment.acc_i}
    ACC_P={experiment.acc_p}
    ACC_IQ={experiment.acc_iq},
    用户问题是{question}"""
    return ask_llm(prompt)

def analyze_experiment_structured(experiment: Experiment):
    prompt=f"""实验参数:
    KF={experiment.kf}
    KINJ={experiment.kinj}
    实验结果:
    ACC_I={experiment.acc_i}
    ACC_P={experiment.acc_p}
    ACC_IQ={experiment.acc_iq}
    请只返回 JSON，不要返回 Markdown，不要添加其他文字。

    格式必须为：
    {{
        "summary": "简短结论",
      "best_readout": "I、IQ 或 P",
      "best_acc": 数字,
      "needs_verification": true 或 false
    }}    
    """
    result=ask_llm(prompt)
    data=json.loads(result)
    return data


if __name__ == "__main__":
    from db import find_experiment_by_id

    experiment = find_experiment_by_id(1)
    if experiment is not None:
        result = analyze_experiment_structured(experiment)
        print(result)
        print(type(result))
        print(result["best_readout"])
