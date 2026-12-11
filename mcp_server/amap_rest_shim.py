"""Amap web-service facsimile backed by the MobilityBench sandbox data.

navi-claw's navigation tools call ``https://restapi.amap.com`` directly.  With
``NAVICLAW_AMAP_REST_BASE`` pointed at this server, those calls are served from
the benchmark's replay data instead of the live Amap API.
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MOBILITY_BENCH_ROOT", str(ROOT))

from mobility_bench.tools.registry import ToolRegistry  # noqa: E402

_loaded = False


def _tool(name: str):
    global _loaded
    if not _loaded:
        ToolRegistry.load_default_tools(mode="sandbox")
        _loaded = True
    return ToolRegistry.get(name)


def _invoke(name: str, args: dict) -> dict:
    tool = _tool(name)
    if tool is None:
        return {"status": 1, "data": {}, "error": f"unknown sandbox tool: {name}"}
    try:
        return tool.invoke(args)
    except Exception as exc:  # noqa: BLE001
        return {"status": 1, "data": {}, "error": str(exc)}


def _poi(location: str = "", name: str = "", address: str = "",
         city: str | None = None) -> dict:
    return {
        "id": name or location,
        "name": name,
        "location": location,
        "address": address,
        "pname": "",
        "cityname": city or "",
        "adname": city or "",
        "typecode": "",
        "type": "",
        "business": {"business_area": ""},
    }


def _ok(pois: list[dict]) -> dict:
    return {"status": "1", "count": str(len(pois)), "info": "OK", "pois": pois}


def _empty(info: str = "OK") -> dict:
    return {"status": "1", "count": "0", "info": info, "pois": []}


def handle(path: str, q: dict[str, str]) -> dict:
    if path == "/v5/place/text":
        keywords = q.get("keywords", "")
        region = q.get("region") or None
        result = _invoke("query_poi", {"keywords": keywords, **({"city": region} if region else {})})
        if result.get("status") != 0:
            return _empty(result.get("error", "not found"))
        data = result.get("data") or {}
        if not data.get("location"):
            return _empty("not found")
        return _ok([_poi(data.get("location", ""), data.get("name", ""), data.get("address", ""), region)])

    if path == "/v5/place/around":
        location = q.get("location", "")
        keywords = q.get("keywords") or None
        radius = int(q.get("radius") or 10000)
        args = {"location": location, "radius": max(1, min(50000, radius))}
        if keywords:
            args["keywords"] = keywords
        result = _invoke("search_around_poi", args)
        if result.get("status") != 0:
            return _empty(result.get("error", "not found"))
        data = result.get("data") or []
        if not isinstance(data, list):
            data = [data]
        return _ok([
            _poi(item.get("location", ""), item.get("name", ""), item.get("address", ""), item.get("city"))
            for item in data if isinstance(item, dict)
        ])

    if path == "/v5/place/detail":
        poi_id = q.get("id", "")
        result = _invoke("query_poi", {"keywords": poi_id})
        if result.get("status") != 0:
            return _empty("not found")
        data = result.get("data") or {}
        if not data.get("location"):
            return _empty("not found")
        return _ok([_poi(data.get("location", ""), data.get("name", ""), data.get("address", ""))])

    if path == "/v3/geocode/geo":
        address = q.get("address", "")
        city = q.get("city") or None
        result = _invoke("query_poi", {"keywords": address, **({"city": city} if city else {})})
        geocodes = []
        if result.get("status") == 0:
            data = result.get("data") or {}
            if data.get("location"):
                geocodes.append({
                    "formatted_address": data.get("name") or data.get("address", ""),
                    "location": data.get("location", ""),
                    "province": "",
                    "city": city or "",
                    "district": "",
                    "adcode": "",
                })
        return {"status": "1", "count": str(len(geocodes)), "info": "OK", "geocodes": geocodes}

    if path == "/v3/geocode/regeo":
        location = q.get("location", "")
        radius = int(q.get("radius") or 1000)
        result = _invoke("reverse_geocoding", {"location": location, "radius": max(1, min(50000, radius))})
        address = ""
        if result.get("status") == 0:
            address = (result.get("data") or {}).get("address", "")
        return {
            "status": "1",
            "info": "OK",
            "regeocode": {
                "formatted_address": address,
                "addressComponent": {"province": "", "city": "", "district": "", "adcode": ""},
                "pois": [],
            },
        }

    if path == "/v3/weather/weatherInfo":
        city = q.get("city", "")
        result = _invoke("weather_query", {"city": city})
        if result.get("status") != 0:
            return {"status": "1", "count": "0", "info": result.get("error", "no weather"), "lives": []}
        data = result.get("data") or {}
        lives = [{
            "province": "",
            "city": data.get("city", city),
            "adcode": city,
            "weather": data.get("weather", ""),
            "temperature": str(data.get("temperature", "")),
            "winddirection": data.get("wind_direction", ""),
            "windpower": str(data.get("wind_power", "")),
            "humidity": str(data.get("humidity", "")),
            "reporttime": data.get("date", ""),
        }]
        return {"status": "1", "count": "1", "info": "OK", "lives": lives}

    return {"status": "0", "info": "unknown endpoint", "infocode": "00000"}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        body = json.dumps(handle(parsed.path, q), ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(os.environ.get("AMAP_REST_PORT", "18783"))
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
