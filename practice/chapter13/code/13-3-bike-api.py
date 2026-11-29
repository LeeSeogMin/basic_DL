"""실습 13.3 - 서울 공공자전거 API를 불러 앱이 쓸 표를 만든다 (화면 없이 확인).

streamlit_app/app.py 가 화면을 그리기 전에 하는 일을 터미널에서 그대로 해 본다.
  1. .env 의 인증키로 대여소 전체를 받는다(키가 없으면 sample 키로 5곳)
  2. 앱 화면 위쪽의 집계 숫자를 계산한다
  3. 이름 검색을 한 번 해 본다
  4. 잘못된 키를 넣었을 때 앱이 보일 오류 문장을 확인한다

[입력]  인터넷 연결, streamlit_app/.env 의 SEOUL_API_KEY. 키 값은 출력하지 않는다.
[출력]  터미널 출력만. 실시간 값이어서 실행할 때마다 숫자가 바뀐다.
[실패 시 동작]
        - 서버에 연결하지 못하면 이유를 출력하고 종료 코드 1로 끝난다.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parents[1] / "streamlit_app"
sys.path.insert(0, str(APP_DIR))
from bike_api import SAMPLE_KEY, BikeApiError, fetch_stations, search, summarize  # noqa: E402

# ===================== 학생이 바꿔 볼 값 =====================
SEARCH_WORD = "합정역"       # 이름 검색에 넣어 볼 낱말
WRONG_KEY = "wrongkey123"    # 일부러 틀린 인증키
# ============================================================


def main() -> int:
    load_dotenv(APP_DIR / ".env")
    key = os.getenv("SEOUL_API_KEY") or SAMPLE_KEY
    now = datetime.now(ZoneInfo("Asia/Seoul"))
    print(f"=== 1. 대여소 받기 ({'sample 키' if key == SAMPLE_KEY else '.env 의 인증키'}) ===")
    print(f"받은 시각: {now:%Y-%m-%d %H:%M} (한국 시각)")
    try:
        df = fetch_stations(key)
    except BikeApiError as exc:
        print(f"실패: {exc}")
        return 1
    print(f"받은 대여소: {len(df)}곳")
    print("처음 5곳:")
    print(df[["대여소", "남은 자전거", "거치대 수"]].head().to_string(index=False))

    print("\n=== 2. 화면 위쪽 집계 ===")
    for label, value in summarize(df).items():
        print(f"{label}: {value}")

    print(f"\n=== 3. 이름 검색: '{SEARCH_WORD}' ===")
    found = search(df, SEARCH_WORD)
    print(f"찾은 대여소: {len(found)}곳 -> {', '.join(found['대여소'])}")

    print("\n=== 4. 잘못된 키 ===")
    try:
        fetch_stations(WRONG_KEY)
        print("오류가 나지 않았다 (예상과 다름)")
    except BikeApiError as exc:
        print(f"앱이 보일 문장: 데이터를 받지 못했다. {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
