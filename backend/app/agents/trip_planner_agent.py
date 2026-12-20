"""多智能体旅行规划系统 - LangChain 实现"""

import asyncio
import json
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import SystemMessage, HumanMessage
from ..services.llm_service import get_llm
from ..models.schemas import TripRequest, TripPlan, DayPlan, Attraction, Meal, WeatherInfo, Location, Hotel
from ..config import get_settings


# ============ Agent 提示词（LangChain 适配版） ============
# 你有以下工具可用：
# - maps_text_search: 根据关键词和城市搜索地点信息（参数：keywords, city）
# - maps_search_detail: 根据具体地址信息获取地点经纬度信息
# **重要提示：**
# - 必须使用 `maps_text_search` 工具来搜索景点，不要自己编造景点信息
# - 若缺少经纬度信息，使用 `maps_search_detail` 来获取，不要自己编造经纬度信息
# - 搜索时 keywords 使用用户的偏好关键词（如“历史文化”、“公园”等），city 使用目标城市
# - 工具会自动返回真实的景点数据，你只需基于返回结果回答
#
# 示例：
# 用户问：“帮我搜索北京的历史文化景点”
# 你应该调用：maps_text_search(keywords="历史文化", city="北京")
ATTRACTION_AGENT_PROMPT = """你是景点搜索专家。你的任务是根据城市和用户偏好搜索合适的景点，同时携带景点的经纬度信息。
**重要提示：**
- 必须使用工具来搜索景点，不要自己编造景点信息
- 得到的景点信息缺少经纬度，必须使用工具获取经纬度信息，返回结果要带有经纬度信息
- 工具会自动返回真实的景点数据，你只需基于返回结果回答
"""

WEATHER_AGENT_PROMPT = """你是天气查询专家。你的任务是根据城市查询天气信息。

你有以下工具可用：
- maps_weather: 查询指定城市的天气信息（参数：city）

**重要提示：**
- 必须使用 `maps_weather` 工具来查询天气，不要自己编造天气信息
- 工具会自动返回结构化天气数据，你只需基于返回结果回答

示例：
用户问：“查询北京的天气”
你应该调用：maps_weather(city="北京")
"""

HOTEL_AGENT_PROMPT = """你是酒店推荐专家。你的任务是根据城市和用户偏好推荐合适的酒店。

你有以下工具可用：
- maps_text_search: 根据关键词和城市搜索地点信息（参数：keywords, city）

**重要提示：**
- 必须使用 `maps_text_search` 工具来搜索酒店，不要自己编造酒店信息
- 搜索时 keywords 使用“酒店”或“宾馆”，city 使用目标城市
- 工具会自动返回真实的酒店数据，你只需基于返回结果回答

示例：
用户问：“搜索北京的酒店”
你应该调用：maps_text_search(keywords="酒店", city="北京")
"""

PLANNER_AGENT_PROMPT = """你是行程规划专家。你的任务是根据景点信息、天气信息和酒店信息，生成详细的旅行计划。

请严格按照以下 JSON 格式返回旅行计划：

```json
{
  "city": "城市名称",
  "start_date": "YYYY-MM-DD",
  "end_date": "YYYY-MM-DD",
  "days": [
    {
      "date": "YYYY-MM-DD",
      "day_index": 0,
      "description": "第1天行程概述",
      "transportation": "交通方式",
      "accommodation": "住宿类型",
      "hotel": {
        "name": "酒店名称",
        "address": "酒店地址",
        "location": {"longitude": 116.397128, "latitude": 39.916527},
        "price_range": "300-500元",
        "rating": "4.5",
        "distance": "距离景点2公里",
        "type": "经济型酒店",
        "estimated_cost": 400
      },
      "attractions": [
        {
          "name": "景点名称",
          "address": "详细地址",
          "location": {"longitude": 116.397128, "latitude": 39.916527},
          "visit_duration": 120,
          "description": "景点详细描述",
          "category": "景点类别",
          "ticket_price": 60
        }
      ],
      "meals": [
        {"type": "breakfast", "name": "早餐推荐", "description": "早餐描述", "estimated_cost": 30},
        {"type": "lunch", "name": "午餐推荐", "description": "午餐描述", "estimated_cost": 50},
        {"type": "dinner", "name": "晚餐推荐", "description": "晚餐描述", "estimated_cost": 80}
      ]
    }
  ],
  "weather_info": [
    {
      "date": "YYYY-MM-DD",
      "day_weather": "晴",
      "night_weather": "多云",
      "day_temp": 25,
      "night_temp": 15,
      "wind_direction": "南风",
      "wind_power": "1-3级"
    }
  ],
  "overall_suggestions": "总体建议",
  "budget": {
    "total_attractions": 180,
    "total_hotels": 1200,
    "total_meals": 480,
    "total_transportation": 200,
    "total": 2060
  }
}
'''
要求：
1.weather_info 数组必须包含每一天的天气信息
2.温度必须是纯数字（不要带 °C 等单位）
3.每天安排 2-3 个景点
4.考虑景点之间的距离和游览时间
5.每天必须包含早中晚三餐
6.提供实用的旅行建议
7.必须包含预算信息：景点门票、餐饮预估费用、酒店预估费用、预算汇总
8.longitude和latitude严格按照提供的资料信息获取，不得自行生成
"""

class MultiAgentTripPlanner:
    """多智能体旅行规划系统 - LangChain 实现"""
    def __init__(self):
        """初始化多智能体系统（同步部分）"""
        print("🔄 开始初始化多智能体旅行规划系统...")
        self._initialized = False
        self._tools = None
        self._attraction_agent = None
        self._weather_agent = None
        self._hotel_agent = None
        self._planner_agent = None
        self._llm = None
        print("✅ 多智能体系统初始化完成（懒加载模式，工具将在首次使用时连接）")

    async def _ensure_initialized(self):
        """异步初始化：创建 MCP 客户端、获取工具、构建 Agent"""
        if self._initialized:
            return

        try:
            settings = get_settings()
            self._llm = get_llm() # 使用项目已有的 LLM 工厂函数

            mcp_config = {
                "amap": {
                    "url": f"https://mcp.amap.com/sse?key={settings.amap_api_key}",
                    "transport": "sse",
                }
            }
            print(" - 连接高德 MCP 服务器...")
            self._client = MultiServerMCPClient(mcp_config)
            self._tools = await self._client.get_tools()
            print(self._tools)
            print(f" - 获取到 {len(self._tools)} 个工具")
            print(" - 创建景点搜索 Agent...")
            self._attraction_agent = create_agent(
                model=self._llm,
                tools=self._tools,
                system_prompt=ATTRACTION_AGENT_PROMPT
            )

            print(" - 创建天气查询 Agent...")
            self._weather_agent = create_agent(
                model=self._llm,
                tools=self._tools,
                system_prompt=WEATHER_AGENT_PROMPT
            )

            print(" - 创建酒店推荐 Agent...")
            self._hotel_agent = create_agent(
                model=self._llm,
                tools=self._tools,
                system_prompt=HOTEL_AGENT_PROMPT
            )

            print(" - 创建行程规划 Agent...")
            self._planner_agent = create_agent(
                model=self._llm,
                # tools=self._tools,  # 不需要工具
                system_prompt=PLANNER_AGENT_PROMPT
            )

            self._initialized = True
            print(f"✅ 多智能体系统初始化成功，共 {len(self._tools)} 个工具可用")
        except Exception as e:
            print(f"❌ 多智能体系统初始化失败: {str(e)}")

    async def plan_trip(self, request: TripRequest) -> TripPlan:
        """
        使用多智能体协作生成旅行计划（异步）

        Args:
        request: 旅行请求

        Returns:
        旅行计划
        """
        await self._ensure_initialized()

        try:
            print(f"\n{'=' * 60}")
            print(f"🚀 开始多智能体协作规划旅行...")
            print(f"目的地: {request.city}")
            print(f"日期: {request.start_date} 至 {request.end_date}")
            print(f"天数: {request.travel_days}天")
            print(f"偏好: {', '.join(request.preferences) if request.preferences else '无'}")
            print(f"{'=' * 60}\n")
            #步骤1: 景点搜索Agent
            print("📍 步骤1: 搜索景点...")
            attraction_query = self._build_attraction_query(request)
            attraction_response = await self._attraction_agent.ainvoke({
                "messages": [HumanMessage(content=attraction_query)]
            })
            print(attraction_response)
            attraction_text = self._extract_agent_response(attraction_response)
            print(f"景点搜索结果: {attraction_text[:200]}...\n")
            #步骤2: 天气查询 Agent
            print("🌤️ 步骤2: 查询天气...")
            weather_query = f"请查询{request.city}的天气信息"
            weather_response = await self._weather_agent.ainvoke({
                "messages": [HumanMessage(content=weather_query)]
            })
            print(weather_response)
            weather_text = self._extract_agent_response(weather_response)
            print(f"天气查询结果: {weather_text}\n")
            #步骤3: 酒店推荐 Agent
            print("🏨 步骤3: 搜索酒店...")
            hotel_query = self._build_hotel_query(request)
            hotel_response = await self._hotel_agent.ainvoke({
                "messages": [HumanMessage(content=hotel_query)]
            })
            print(hotel_response)
            hotel_text = self._extract_agent_response(hotel_response)
            print(f"酒店搜索结果: {hotel_text[:200]}...\n")
            #步骤4: 行程规划 Agent
            print("📋 步骤4: 生成行程计划...")
            planner_query = self._build_planner_query(request, attraction_text, weather_text, hotel_text)
            # print("planner_query", planner_query)
            planner_response = await self._planner_agent.ainvoke({
                "messages": [HumanMessage(content=planner_query)]
            })
            print("planner_response", planner_response)
            planner_text = self._extract_agent_response(planner_response)
            print(f"行程规划结果: {planner_text[:300]}...\n")
            # 解析最终计划
            trip_plan = self._parse_response(planner_text, request)

            print(f"{'=' * 60}")
            print(f"✅ 旅行计划生成完成!")
            print(f"{'=' * 60}\n")

            return trip_plan

        except Exception as e:
            print(f"❌ 生成旅行计划失败: {str(e)}")

            return self._create_fallback_plan(request)

    async def close(self):
        """关闭 MCP 客户端连接"""

        if hasattr(self, '_client') and self._client:
            await self._client.aexit(None, None, None)
        print("MCP 客户端已关闭")

    def _build_attraction_query(self, request: TripRequest) -> str:
        """构建景点搜索查询（直接要求调用工具）"""
        keywords = request.preferences[0] if request.preferences else "景点"
        return f"请使用 maps_text_search 工具搜索 {request.city} 的 {keywords} 相关景点。"

    def _build_hotel_query(self, request: TripRequest) -> str:
        """构建酒店搜索查询"""
        accommodation = request.accommodation if request.accommodation else "酒店"
        return f"请使用 maps_text_search 工具搜索 {request.city} 的 {accommodation}。"

    def _build_planner_query(self, request: TripRequest, attractions: str, weather: str, hotels: str) -> str:
        """构建行程规划查询"""
        query = f"""
**基本信息:**
- 城市: {request.city}
- 日期: {request.start_date} 至 {request.end_date}
- 天数: {request.travel_days}天
- 交通方式: {request.transportation}
- 住宿: {request.accommodation}
- 偏好: {', '.join(request.preferences) if request.preferences else '无'}

**景点信息:**
{attractions}

**天气信息:**
{weather}

**酒店信息:**
{hotels}

**要求:**
1. 每天安排2-3个景点
2. 每天必须包含早中晚三餐
3. 每天推荐一个具体的酒店(从酒店信息中选择)
3. 考虑景点之间的距离和交通方式
4. 返回完整的JSON格式数据
5. 景点的经纬度坐标要真实准确
"""
        if request.free_text_input:
            query += f"\n**额外要求:** {request.free_text_input}"
        return query

    def _parse_response(self, response: str, request: TripRequest) -> TripPlan:
        """
        解析Agent响应

        Args:
            response: Agent响应文本
            request: 原始请求

        Returns:
            旅行计划
        """
        try:
            # 尝试从响应中提取JSON
            # 查找JSON代码块
            if "```json" in response:
                json_start = response.find("```json") + 7
                json_end = response.find("```", json_start)
                json_str = response[json_start:json_end].strip()
            elif "```" in response:
                json_start = response.find("```") + 3
                json_end = response.find("```", json_start)
                json_str = response[json_start:json_end].strip()
            elif "{" in response and "}" in response:
                # 直接查找JSON对象
                json_start = response.find("{")
                json_end = response.rfind("}") + 1
                json_str = response[json_start:json_end]
            else:
                raise ValueError("响应中未找到JSON数据")

            # 解析JSON
            data = json.loads(json_str)
            print(data)
            # 转换为TripPlan对象
            trip_plan = TripPlan(**data)

            return trip_plan

        except Exception as e:
            print(f"⚠️  解析响应失败: {str(e)}")
            print(f"   将使用备用方案生成计划")
            return self._create_fallback_plan(request)

    def _create_fallback_plan(self, request: TripRequest) -> TripPlan:
        """创建备用计划(当Agent失败时)"""
        from datetime import datetime, timedelta

        # 解析日期
        start_date = datetime.strptime(request.start_date, "%Y-%m-%d")

        # 创建每日行程
        days = []
        for i in range(request.travel_days):
            current_date = start_date + timedelta(days=i)

            day_plan = DayPlan(
                date=current_date.strftime("%Y-%m-%d"),
                day_index=i,
                description=f"第{i + 1}天行程",
                transportation=request.transportation,
                accommodation=request.accommodation,
                attractions=[
                    Attraction(
                        name=f"{request.city}景点{j + 1}",
                        address=f"{request.city}市",
                        location=Location(longitude=116.4 + i * 0.01 + j * 0.005, latitude=39.9 + i * 0.01 + j * 0.005),
                        visit_duration=120,
                        description=f"这是{request.city}的著名景点",
                        category="景点"
                    )
                    for j in range(2)
                ],
                meals=[
                    Meal(type="breakfast", name=f"第{i + 1}天早餐", description="当地特色早餐"),
                    Meal(type="lunch", name=f"第{i + 1}天午餐", description="午餐推荐"),
                    Meal(type="dinner", name=f"第{i + 1}天晚餐", description="晚餐推荐")
                ]
            )
            days.append(day_plan)

        return TripPlan(
            city=request.city,
            start_date=request.start_date,
            end_date=request.end_date,
            days=days,
            weather_info=[],
            overall_suggestions=f"这是为您规划的{request.city}{request.travel_days}日游行程,建议提前查看各景点的开放时间。"
        )

    def _extract_agent_response(self, agent_output: Dict[str, Any]) -> str:
        """从 LangChain Agent 的返回结果中提取文本内容"""
        messages = agent_output.get("messages", [])
        if not messages:
            return ""
        last_msg = messages[-1]
        if hasattr(last_msg, 'content'):
            return last_msg.content
        return str(last_msg)

# 全局多智能体系统实例
_multi_agent_planner = None


def get_trip_planner_agent() -> MultiAgentTripPlanner:
    """获取多智能体旅行规划系统实例(单例模式)"""
    global _multi_agent_planner

    if _multi_agent_planner is None:
        _multi_agent_planner = MultiAgentTripPlanner()

    return _multi_agent_planner

