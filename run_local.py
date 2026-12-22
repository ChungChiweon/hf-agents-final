"""Space 없이 이 PC에서 최종 과제를 돌리는 실행기.

강좌 템플릿(template/app.py)의 run_and_submit_all 을 Gradio 없이 단계별로 나눈 것이에요.

  python run_local.py fetch            문제 20개와 첨부 파일을 받아 둡니다 (questions.json, files/)
  python run_local.py run              agent.py 의 MyAgent 로 답을 만들어 answers.json 에 저장
  python run_local.py run --only 3 8   3번, 8번만 다시 풀기 (1부터 셈)
  python run_local.py submit --username <HF아이디> --code-url <공개 코드 링크>
                                       answers.json 을 채점 서버에 제출 (점수가 리더보드에 올라감)

run 은 제출하지 않아요. 답을 확인한 뒤 원할 때만 submit 하세요.
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

API_URL = "https://agents-course-unit4-scoring.hf.space"
ROOT = Path(__file__).resolve().parent
QUESTIONS = ROOT / "questions.json"
ANSWERS = ROOT / "answers.json"
FILES = ROOT / "files"
WORKERS = 3  # 동시에 푸는 문제 수 (무료 등급 분당 한도 때문에 작게)


def fetch() -> None:
    r = requests.get(f"{API_URL}/questions", timeout=30)
    r.raise_for_status()
    questions = r.json()
    FILES.mkdir(exist_ok=True)
    for q in questions:
        name = q.get("file_name")
        if not name:
            continue
        dest = FILES / name
        if dest.exists():
            continue
        f = requests.get(f"{API_URL}/files/{q['task_id']}", timeout=60)
        if not f.ok:
            print(f"  file: {name} NOT AVAILABLE from server ({f.status_code}); agent gets file_path=None")
            continue
        dest.write_bytes(f.content)
        print(f"  file: {name} ({len(f.content)} bytes)")
    QUESTIONS.write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(questions)} questions to {QUESTIONS.name}")


def run(only: list[int] | None) -> None:
    from agent import MyAgent

    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    answers = json.loads(ANSWERS.read_text(encoding="utf-8")) if ANSWERS.exists() else {}
    lock = threading.Lock()

    def solve(item: tuple[int, dict]) -> None:
        i, q = item
        name = q.get("file_name")
        file_path = str(FILES / name) if name and (FILES / name).exists() else None
        t = time.time()
        error = ""
        try:
            answer = str(MyAgent()(q["question"], file_path, name if name and not file_path else None)).strip()
        except Exception as e:  # keep going; one failure should not lose the other answers
            answer, error = "", f" ERROR {type(e).__name__}: {str(e)[:200]}"
        with lock:
            if answer or q["task_id"] not in answers:  # a failed rerun keeps the earlier answer
                answers[q["task_id"]] = answer
            ANSWERS.write_text(json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"RESULT [{i}/{len(questions)}] {time.time() - t:.0f}s {answer!r}{error}", flush=True)

    items = [(i, q) for i, q in enumerate(questions, start=1) if not only or i in only]
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(solve, items))
    print(f"\nSaved answers to {ANSWERS.name}. Nothing was submitted.")


def submit(username: str, code_url: str) -> None:
    answers = json.loads(ANSWERS.read_text(encoding="utf-8"))
    payload = {
        "username": username.strip(),
        "agent_code": code_url,
        "answers": [{"task_id": k, "submitted_answer": v} for k, v in answers.items()],
    }
    r = requests.post(f"{API_URL}/submit", json=payload, timeout=120)
    if not r.ok:
        sys.exit(f"Submission failed: {r.status_code} {r.text[:500]}")
    d = r.json()
    print(f"Score: {d.get('score')}% ({d.get('correct_count')}/{d.get('total_attempted')} correct)")
    print(f"Message: {d.get('message')}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    pr = sub.add_parser("run")
    pr.add_argument("--only", type=int, nargs="+")
    ps = sub.add_parser("submit")
    ps.add_argument("--username", required=True)
    ps.add_argument("--code-url", required=True)
    a = p.parse_args()
    if a.cmd == "fetch":
        fetch()
    elif a.cmd == "run":
        run(a.only)
    else:
        submit(a.username, a.code_url)


if __name__ == "__main__":
    main()
