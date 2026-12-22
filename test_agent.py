"""기능 확인용 시험 5문제. GAIA 문제가 아니며 채점 서버에 아무것도 보내지 않는다.

  .venv\\Scripts\\python test_agent.py
"""
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from smolagents import LogLevel

from agent import MyAgent

XLSX = Path(tempfile.mkdtemp()) / "sales.xlsx"
pd.DataFrame({
    "Item": ["Burger", "Cola", "Salad", "Coffee", "Fries"],
    "Type": ["food", "drink", "food", "drink", "food"],
    "Sales": [1200.5, 310, 455.25, 280, 199.75],
}).to_excel(XLSX, index=False)

CASES = [
    ("여러 단계 검색", "In which city was the architect who designed the Sydney Opera House born? Give only the city name.", None, "Copenhagen"),
    ("위키백과 표 읽기", "How many gold medals did Canada win at the 1928 Summer Olympics?", None, "4"),
    ("파이썬 계산", "What is the sum of all prime numbers below 100?", None, "1060"),
    ("목록 형식", "Give the chemical symbols of the noble gases with an atomic number below 60, in alphabetical order, as a comma separated list.", None, "Ar, He, Kr, Ne, Xe"),
    ("첨부 엑셀", "The attached spreadsheet lists sales. What are the total sales of food, not including drinks? Answer with two decimal places.", str(XLSX), "1855.50"),
]


def run(case):
    name, question, file_path, expected = case
    agent = MyAgent()
    agent.agent.logger.level = LogLevel.OFF
    t = time.time()
    try:
        got = agent(question, file_path)
    except Exception as e:
        got = f"ERROR {type(e).__name__}: {str(e)[:200]}"
    steps = [s for s in agent.agent.memory.steps if hasattr(s, "step_number")]
    calls = " ".join(s.code_action or "" for s in steps)
    used = [n for n in ("wikipedia_search", "web_search", "visit_webpage") if n + "(" in calls]
    errors = [str(s.error)[:420] for s in steps if s.error]
    return name, got == expected, got, expected, len(steps), time.time() - t, used, errors


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:  # 무료 등급 분당 한도를 넘지 않게 3개씩
        results = list(pool.map(run, CASES))
    for name, ok, got, expected, steps, sec, used, errors in results:
        print(f"{'PASS' if ok else 'FAIL'} {name}: {got!r} (expected {expected!r}) steps={steps} {sec:.0f}s tools={used}")
        for e in errors:
            print("     step error:", " ".join(e.split()))
    print(f"{sum(r[1] for r in results)}/{len(results)} passed")
