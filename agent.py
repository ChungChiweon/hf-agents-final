"""에이전트 본체 (과제).

MyAgent.__call__ 이 질문 문자열을 받아 답 문자열 하나를 돌려준다.
채점은 정답과 글자까지 똑같은지(EXACT MATCH)로 하므로 답만 돌려준다.
file_path 는 첨부 파일을 받았을 때만 들어온다 (없으면 None).
"""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from smolagents import ChatMessage, CodeAgent, MessageRole, OpenAIServerModel

from tools import LimitedWebSearch, ReadWebpage, WikipediaSearchWithFallback

load_dotenv(Path(__file__).resolve().parent / ".env")

INSTRUCTIONS = """
How to work:
- First work out exactly what is asked and what form the answer must take.
- Use search, page reading and Python calculation when they are needed. Do not rely on memory for facts you can check.
- If a search fails or is unhelpful, change strategy: shorter keywords, another tool, or a related page.
- Cross-check the result with a second passage or source when you can.
- If the question can be solved by reasoning alone, solve it directly.
- Never invent sources or data. If you cannot fully confirm the answer, give your best supported one.

The value passed to final_answer:
- Only the answer itself: no explanation, citation, markdown, or prefix such as "FINAL ANSWER".
- Follow the unit, language, number format, order and separators the question asks for.
- Unless the question says otherwise: numbers as plain digits without thousands separators or units;
  text without a leading article or a final period; lists separated by a comma and a space.
"""


def clean_answer(answer: object) -> str:
    """모델이 지시를 어기고 붙인 접두어·마크다운만 걷어낸다. 내용은 바꾸지 않는다."""
    if isinstance(answer, (list, tuple)):
        answer = ", ".join(str(x) for x in answer)
    text = str(answer).strip()
    text = re.sub(r"^(\*\*)?\s*(the\s+)?(final\s+)?answer\s*(is\s*)?:\s*(\*\*)?\s*", "", text, flags=re.IGNORECASE)
    for mark in ("**", "`"):
        if len(text) > 2 * len(mark) and text.startswith(mark) and text.endswith(mark):
            text = text[len(mark):-len(mark)]
    return text.strip()


def looks_unfinished(answer: str) -> bool:
    """답이 아니라 코드나 긴 설명으로 보이는지."""
    return not answer or "``" in answer or "\n" in answer or len(answer) > 200


class MyAgent:
    def __init__(self):
        # 1. 모델 연결 (Gemini 무료 등급, OpenAI 호환 주소)
        self.model = OpenAIServerModel(
            model_id="gemini-3.5-flash-lite",
            api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=os.environ["GEMINI_API_KEY"],
            client_kwargs={"timeout": 60, "max_retries": 5},  # 혼잡(503)·분당 한도(429) 때 간격을 늘려 가며 재시도
        )
        # 2. 도구: 위키백과 검색(부족하면 웹 검색 보충), 웹 검색, 웹페이지 읽기
        self.tools = [WikipediaSearchWithFallback(), LimitedWebSearch(), ReadWebpage()]
        # 3. 에이전트
        self.agent = CodeAgent(
            tools=self.tools,
            model=self.model,
            max_steps=10,
            additional_authorized_imports=[
                "pandas",
                "numpy",
                "math",
                "datetime",
                "re",
                "json",
                "statistics",
                "collections",
                "itertools",
                "csv"
            ],
            instructions=INSTRUCTIONS,
            code_block_tags="markdown",  # Gemini 가 기본 <code> 태그를 자주 빠뜨려서 ```python 형식을 쓴다
        )
        print("MyAgent initialized.")

    def _extract_answer(self, question: str, draft: str) -> str:
        """단계를 다 썼거나 답이 코드·설명으로 나왔을 때, 찾은 내용에서 답만 다시 뽑는다."""
        messages = self.agent.write_memory_to_messages()
        messages.append(ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": (
            "Stop working now. Do not write code or call tools. Using only what was found above, "
            f"answer this question:\n\n{question}\n\nDraft answer (may be badly formatted):\n{draft[:2000]}\n\n"
            "Reply with a single line holding only the answer, in the form the question asks for: "
            "no explanation, markdown or prefix. Search results and page text above count as evidence, "
            "even if they appear only once: give the best supported answer. A name or value that appears only in "
            "your own queries or guesses is not evidence. Reply unknown only if there is no evidence for any answer"
        )}]))
        return clean_answer(self.model.generate(messages).content or "unknown")

    def __call__(self, question: str, file_path: str | None = None, missing_file: str | None = None) -> str:
        task = question
        if file_path:
            task += f"\n\nThe attached file is saved at: {file_path}"
        if missing_file:
            task += (
                f"\n\nNote: the attached file ({missing_file}) could not be downloaded and is not on this computer. "
                "Do not look for it or guess its contents. If the question cannot be answered without it, "
                'call final_answer("unknown") right away.'
            )
        # run() 은 문제마다 기억을 새로 시작한다 (reset=True 가 기본값).
        result = self.agent.run(task, return_full_result=True)
        answer = clean_answer(result.output)
        if result.state != "success" or looks_unfinished(answer):
            answer = self._extract_answer(question, answer)
            if looks_unfinished(answer):
                answer = "unknown"
        return answer
