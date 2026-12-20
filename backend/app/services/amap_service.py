"""高德地图 MCP 服务封装 - LangChain 实现"""

import asyncio
import json
import re
from typing import List, Dict, Any, Optional
from langchain_mcp_adapters.client import MultiServerMCPClient
from backend.app.config import get_settings
from backend.app.models.schemas import Location, POIInfo, WeatherInfo


class AmapService:
    """高德地图服务封装类（基于 LangChain MCP 适配器）"""

    def __init__(self, api_key: str):
        """
        初始化服务（私有构造，请使用 get_amap_service() 获取实例）

        Args:
            api_key: 高德地图 API Key
        """
        self.api_key = api_key
        self.client: Optional[MultiServerMCPClient] = None
        self.tools: Dict[str, Any] = {}  # 工具名称 -> 可调用工具
        self._initialized = False

    async def _ensure_initialized(self):
        """异步初始化 MCP 客户端并获取工具"""
        if self._initialized:
            return

        mcp_config = {
            "amap": {
                "url": f"https://mcp.amap.com/sse?key={self.api_key}",
                "transport": "sse",
            }
        }

        self.client = MultiServerMCPClient(mcp_config)
        tools = await self.client.get_tools()

        # 建立工具名到可调用对象的映射
        for tool in tools:
            self.tools[tool.name] = tool

        self._initialized = True
        print(f"✅ 高德地图 MCP 服务初始化成功，获取到 {len(self.tools)} 个工具")

    async def close(self):
        """关闭 MCP 客户端连接"""
        if self.client:
            await self.client.__aexit__(None, None, None)
            self._initialized = False
            print("高德地图 MCP 服务已关闭")

    async def _call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """
        调用指定的 MCP 工具

        Args:
            tool_name: 工具名称（如 maps_text_search）
            arguments: 工具参数字典

        Returns:
            工具返回的原始字符串（通常是 JSON）
        """
        await self._ensure_initialized()

        tool = self.tools.get(tool_name)
        if not tool:
            raise ValueError(f"未找到工具: {tool_name}，可用工具: {list(self.tools.keys())}")

        # 工具是 StructuredTool，调用时传入参数
        result = await tool.ainvoke(arguments)
        # 结果可能是字符串或复杂对象，统一转为字符串
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False)

    async def search_poi(self, keywords: str, city: str, citylimit: bool = True) -> List[POIInfo]:
        """
        搜索 POI

        Args:
            keywords: 搜索关键词
            city: 城市
            citylimit: 是否限制在城市范围内

        Returns:
            POI 信息列表
        """
        try:
            result_str = await self._call_tool("maps_text_search", {
                "keywords": keywords,
                "city": city,
                "citylimit": str(citylimit).lower()
            })

            # 解析返回的 JSON 数据
            data = json.loads(result_str)
            # 根据高德 MCP 实际返回结构提取 POI 列表
            poi_list = []
            # 常见结构: {"data": [...]} 或直接是数组，需根据实际情况调整
            items = data.get("data", data) if isinstance(data, dict) else data
            if isinstance(items, list):
                for item in items:
                    poi = POIInfo(
                        name=item.get("name"),
                        address=item.get("address"),
                        location=Location(
                            longitude=float(item.get("location", "0,0").split(",")[0]),
                            latitude=float(item.get("location", "0,0").split(",")[1])
                        ) if item.get("location") else None,
                        pname=item.get("pname"),
                        cityname=item.get("cityname"),
                        adname=item.get("adname"),
                        type=item.get("type"),
                        typecode=item.get("typecode"),
                        tel=item.get("tel"),
                        photos=item.get("photos")
                    )
                    poi_list.append(poi)
            return poi_list

        except Exception as e:
            print(f"❌ POI 搜索失败: {str(e)}")
            return []

    async def get_weather(self, city: str) -> List[WeatherInfo]:
        """
        查询天气

        Args:
            city: 城市名称

        Returns:
            天气信息列表
        """
        try:
            result_str = await self._call_tool("maps_weather", {"city": city})
            data = json.loads(result_str)

            weather_list = []
            # 高德天气返回结构: {"lives": [...]}
            lives = data.get("lives", data.get("data", []))
            if isinstance(lives, list):
                for w in lives:
                    weather = WeatherInfo(
                        province=w.get("province"),
                        city=w.get("city"),
                        adcode=w.get("adcode"),
                        weather=w.get("weather"),
                        temperature=w.get("temperature"),
                        winddirection=w.get("winddirection"),
                        windpower=w.get("windpower"),
                        humidity=w.get("humidity"),
                        reporttime=w.get("reporttime")
                    )
                    weather_list.append(weather)
            return weather_list

        except Exception as e:
            print(f"❌ 天气查询失败: {str(e)}")
            return []

    async def plan_route(
        self,
        origin_address: str,
        destination_address: str,
        origin_city: Optional[str] = None,
        destination_city: Optional[str] = None,
        route_type: str = "walking"
    ) -> Dict[str, Any]:
        """
        规划路线

        Args:
            origin_address: 起点地址
            destination_address: 终点地址
            origin_city: 起点城市
            destination_city: 终点城市
            route_type: 路线类型 (walking/driving/transit)

        Returns:
            路线信息字典
        """
        try:
            tool_map = {
                "walking": "maps_direction_walking_by_address",
                "driving": "maps_direction_driving_by_address",
                "transit": "maps_direction_transit_integrated_by_address"
            }
            tool_name = tool_map.get(route_type, "maps_direction_walking_by_address")

            arguments = {
                "origin_address": origin_address,
                "destination_address": destination_address
            }
            if route_type == "transit":
                if origin_city:
                    arguments["origin_city"] = origin_city
                if destination_city:
                    arguments["destination_city"] = destination_city
            else:
                if origin_city:
                    arguments["origin_city"] = origin_city
                if destination_city:
                    arguments["destination_city"] = destination_city

            result_str = await self._call_tool(tool_name, arguments)
            data = json.loads(result_str)
            return data

        except Exception as e:
            print(f"❌ 路线规划失败: {str(e)}")
            return {}

    async def geocode(self, address: str, city: Optional[str] = None) -> Optional[Location]:
        """
        地理编码（地址转坐标）

        Args:
            address: 地址
            city: 城市

        Returns:
            经纬度坐标
        """
        try:
            arguments = {"address": address}
            if city:
                arguments["city"] = city

            result_str = await self._call_tool("maps_geo", arguments)
            data = json.loads(result_str)

            # 高德地理编码返回: {"geocodes": [{"location": "116.397128,39.916527"}]}
            geocodes = data.get("geocodes", [])
            if geocodes and "location" in geocodes[0]:
                lng, lat = map(float, geocodes[0]["location"].split(","))
                return Location(longitude=lng, latitude=lat)
            return None

        except Exception as e:
            print(f"❌ 地理编码失败: {str(e)}")
            return None

    async def get_poi_detail(self, poi_id: str) -> Dict[str, Any]:
        """
        获取 POI 详情

        Args:
            poi_id: POI ID

        Returns:
            POI 详情信息
        """
        try:
            result_str = await self._call_tool("maps_search_detail", {"id": poi_id})
            data = json.loads(result_str)
            return data
        except Exception as e:
            print(f"❌ 获取 POI 详情失败: {str(e)}")
            return {}


# 单例模式管理
_amap_service: Optional[AmapService] = None


async def get_amap_service() -> AmapService:
    """
    获取高德地图服务实例（单例模式，异步初始化）

    Returns:
        AmapService 实例
    """
    global _amap_service
    if _amap_service is None:
        settings = get_settings()
        if not settings.amap_api_key:
            raise ValueError("高德地图 API Key 未配置，请在 .env 文件中设置 AMAP_API_KEY")
        _amap_service = AmapService(settings.amap_api_key)
        await _amap_service._ensure_initialized()
    return _amap_service


async def close_amap_service():
    """关闭全局服务（应用退出时调用）"""
    global _amap_service
    if _amap_service:
        await _amap_service.close()
        _amap_service = None