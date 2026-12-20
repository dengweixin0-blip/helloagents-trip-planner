"""启动脚本"""
"""启动脚本"""
import os
import sys

# 强制把当前目录放在第一位，优先使用本地的 app 文件夹
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# 如果已经有 app 模块被加载，强制删除
if 'app' in sys.modules:
    del sys.modules['app']

# 以下是原来的代码
import uvicorn
from app.config import get_settings

# ... 其余代码不变

import uvicorn
from app.config import get_settings

# 1. LangSmith的API端点（固定值，无需修改）
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
# 2. LangSmith的API密钥：从环境变量读取（.env 或系统环境变量），不要硬编码进代码
#    未配置时自动关闭链路追踪，不影响主流程
if os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "trip-planner")


if __name__ == "__main__":
    settings = get_settings()
    
    uvicorn.run(
        "app.api.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
        log_level=settings.log_level.lower()
    )

