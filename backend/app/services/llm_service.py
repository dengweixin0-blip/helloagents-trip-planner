"""LLM服务模块 - LangChain 实现"""

import os
from typing import Optional
from langchain_openai import ChatOpenAI
from backend.app.config import get_settings

# 全局 LLM 实例
_llm_instance: Optional[ChatOpenAI] = None
_llm_config = None  # 用于记录配置信息


def get_llm() -> ChatOpenAI:
    """
    获取 LLM 实例（单例模式）

    支持通过环境变量或 settings 配置：
    - OPENAI_API_KEY: API 密钥
    - OPENAI_BASE_URL: 自定义 API 地址（可选，默认 OpenAI 官方）
    - OPENAI_MODEL: 模型名称（可选，默认 gpt-3.5-turbo）
    - LLM_TEMPERATURE: 温度参数（可选，默认 0.7）

    Returns:
        ChatOpenAI 实例
    """
    global _llm_instance, _llm_config

    if _llm_instance is None:
        settings = get_settings()

        # 读取配置，优先级：环境变量 > settings > 默认值
        api_key = os.getenv("LLM_API_KEY") or getattr(settings, "openai_api_key", None)
        base_url = os.getenv("LLM_BASE_URL") or getattr(settings, "openai_base_url", None)
        model = os.getenv("LLM_MODEL_ID") or getattr(settings, "openai_model", "gpt-3.5-turbo")
        temperature = float(os.getenv("LLM_TEMPERATURE", getattr(settings, "llm_temperature", 0.7)))

        if not api_key:
            raise ValueError(
                "未找到 OpenAI API Key。请设置环境变量 OPENAI_API_KEY 或在配置中设置 openai_api_key"
            )

        # 创建 ChatOpenAI 实例
        _llm_instance = ChatOpenAI(
            model=model,
            temperature=temperature,
            openai_api_key=api_key,
            base_url=base_url,  # 如果为 None，则使用默认 OpenAI 地址
        )

        # 保存配置信息用于打印
        _llm_config = {
            "provider": "OpenAI" if base_url is None or "openai" in base_url else "Custom",
            "model": model,
            "base_url": base_url or "https://api.openai.com/v1",
        }

        print(f"✅ LLM 服务初始化成功 (LangChain)")
        print(f"   提供商: {_llm_config['provider']}")
        print(f"   模型: {_llm_config['model']}")
        print(f"   API 地址: {_llm_config['base_url']}")

    return _llm_instance


def reset_llm():
    """重置 LLM 实例（用于测试或重新配置）"""
    global _llm_instance, _llm_config
    _llm_instance = None
    _llm_config = None
    print("🔄 LLM 实例已重置")