"""서울시 공공자전거 실시간 대여정보 API를 부르는 함수 모음 (화면 코드 없음).

app.py(Streamlit 화면)와 code/13-3-bike-api.py(실행 기록용 스크립트)가 함께 쓴다.

[입력]  서울 열린데이터광장 인증키. 키가 없으면 "sample"을 쓰며, 이때는 대여소 5곳만 받는다.
[출력]  대여소 한 곳이 한 줄인 pandas DataFrame.
[실패 시 동작]
        - 인터넷 연결 실패와 API가 돌려준 오류(잘못된 키 등)를 구분해 BikeApiError를 낸다.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

import pandas as pd

BASE_URL = "http://openapi.seoul.go.kr:8088/{key}/json/bikeList/{start}/{end}/"
SAMPLE_KEY = "sample"
SAMPLE_LIMIT = 5        # sample 키로 한 번에 받을 수 있는 최대 건수
PAGE_SIZE = 1000        # 인증키 한 번 요청에 받을 수 있는 최대 건수

# API 필드 이름 -> 화면에 쓸 이름
COLUMNS = {
    "stationName": "대여소",
    "parkingBikeTotCnt": "남은 자전거",
    "rackTotCnt": "거치대 수",
    "stationLatitude": "lat",
    "stationLongitude": "lon",
}


class BikeApiError(RuntimeError):
    """API 호출이 실패했을 때 사람이 읽을 이유를 담는다."""


def _get(url: str, timeout: float) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            text = resp.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError) as exc:
        raise BikeApiError(f"서버에 연결하지 못했다: {exc}") from exc

    # 오류일 때는 json 주소로 불러도 XML이 온다: <CODE>INFO-100</CODE><MESSAGE>...</MESSAGE>
    if text.lstrip().startswith("<"):
        code = re.search(r"<CODE>(.*?)</CODE>", text)
        msg = re.search(r"<!\[CDATA\[(.*?)\]\]>", text, re.S)
        raise BikeApiError(
            f"API 오류 {code.group(1) if code else '?'}: "
            f"{msg.group(1).splitlines()[0] if msg else text[:100]}"
        )
    data = json.loads(text)
    if "rentBikeStatus" not in data:
        result = data.get("RESULT", {})
        raise BikeApiError(f"API 오류 {result.get('CODE', '?')}: {result.get('MESSAGE', '')}")
    return data["rentBikeStatus"]


def fetch_stations(key: str = SAMPLE_KEY, timeout: float = 10.0) -> pd.DataFrame:
    """대여소 전체(sample 키면 5곳)를 받아 DataFrame으로 돌려준다."""
    key = (key or SAMPLE_KEY).strip()
    rows: list[dict] = []
    if key == SAMPLE_KEY:
        rows = _get(BASE_URL.format(key=key, start=1, end=SAMPLE_LIMIT), timeout)["row"]
    else:
        start = 1
        while True:
            try:
                page = _get(BASE_URL.format(key=key, start=start, end=start + PAGE_SIZE - 1), timeout)
            except BikeApiError as exc:
                # 대여소 수가 1000의 배수이면 마지막 요청에 "데이터 없음"(INFO-200)이 온다
                if rows and "INFO-200" in str(exc):
                    break
                raise
            rows += page["row"]
            if len(page["row"]) < PAGE_SIZE:
                break
            start += PAGE_SIZE

    df = pd.DataFrame(rows)[list(COLUMNS)].rename(columns=COLUMNS)
    for col in ["남은 자전거", "거치대 수", "lat", "lon"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def summarize(df: pd.DataFrame) -> dict:
    """화면 위쪽에 보일 집계 숫자."""
    return {
        "대여소 수": len(df),
        "남은 자전거 합계": int(df["남은 자전거"].sum()),
        "자전거가 0대인 대여소": int((df["남은 자전거"] == 0).sum()),
    }


def search(df: pd.DataFrame, word: str) -> pd.DataFrame:
    """대여소 이름에 word가 들어간 줄만 남긴다. 빈칸이면 전부 돌려준다."""
    word = word.strip()
    if not word:
        return df
    return df[df["대여소"].str.contains(word, regex=False)]
