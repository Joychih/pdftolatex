import json
import os
import re
import tempfile
import time
from typing import Any, Dict, List, Tuple

import google.generativeai as genai
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from google.api_core import exceptions as gexc
from PyPDF2 import PdfReader, PdfWriter

MODEL_PREFERRED = [
    "gemini-2.5-pro",
    "gemini-pro-latest",
    "gemini-1.5-pro",
    "gemini-1.5-pro-latest",
]
MAX_PDF_SIZE_BYTES = 50 * 1024 * 1024
POLL_INTERVAL_SEC = 2
POLL_TIMEOUT_SEC = 300
MAX_RETRIES = 3
RETRY_BASE_SEC = 2
FAST_POLL_INTERVAL_SEC = 1
FAST_POLL_TIMEOUT_SEC = 120
FAST_MAX_RETRIES = 1
FAST_MAX_OUTPUT_TOKENS = 2048
ACCURATE_MAX_OUTPUT_TOKENS = 8192

SYSTEM_PROMPT = (
    "You are a professional math editor. Extract text, problems, and solutions. "
    "Preserve original problem IDs. If a geometric figure is present, generate precise TikZ code. "
    "Format options as (A)(B)(C)(D) vertically. "
    "Always populate problem_latex with best-effort LaTeX text. "
    "If solution is missing, set solution_latex to an empty string. "
    "Return JSON with schema: {\"problems\":[{\"id\":\"\",\"summary\":\"\",\"problem_latex\":\"\","
    "\"solution_latex\":\"\",\"figure_tikz\":\"\"}]}"
)


def configure_genai(api_key: str) -> None:
    genai.configure(api_key=api_key)


def list_available_models() -> List[str]:
    models = list(genai.list_models())
    available: List[str] = []
    for m in models:
        name = getattr(m, "name", "")
        if not name:
            continue
        if "generateContent" not in getattr(m, "supported_generation_methods", []):
            continue
        available.append(name.replace("models/", ""))
    return available


def resolve_model_name(available: List[str]) -> str:
    for name in MODEL_PREFERRED:
        if name in available:
            return name
    for name in available:
        if name.startswith("gemini-2.5-pro"):
            return name
    for name in available:
        if name.startswith("gemini-pro"):
            return name
    raise RuntimeError("找不到可用模型")


def resolve_flash_model(available: List[str]) -> str:
    for name in ["gemini-2.5-flash", "gemini-flash-latest", "gemini-2.0-flash"]:
        if name in available:
            return name
    for name in available:
        if "flash" in name:
            return name
    raise RuntimeError("找不到可用的 Flash 模型")


def validate_api_key(api_key: str) -> Tuple[bool, str]:
    try:
        configure_genai(api_key)
        available = list_available_models()
        resolved = resolve_model_name(available)
        st.session_state.resolved_model = resolved
        st.session_state.available_models = available
        genai.get_model(resolved)
        return True, ""
    except Exception as exc:  # noqa: BLE001
        return False, f"API 金鑰驗證失敗：{exc}"


def wait_for_file_active(
    file_obj: Any,
    poll_interval_sec: int = POLL_INTERVAL_SEC,
    poll_timeout_sec: int = POLL_TIMEOUT_SEC,
) -> Any:
    start = time.time()
    while True:
        latest = genai.get_file(file_obj.name)
        state = getattr(latest, "state", None)
        state_name = getattr(state, "name", "UNKNOWN")
        if state_name == "ACTIVE":
            return latest
        if state_name == "FAILED":
            raise RuntimeError("檔案處理失敗")
        if time.time() - start > poll_timeout_sec:
            raise TimeoutError("檔案等待逾時")
        time.sleep(poll_interval_sec)


def _extract_json_block(text: str) -> str:
    fenced = re.search(r"```(?:json)?\s*({.*?})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return text
    return text[start : end + 1]


def _escape_invalid_backslashes(text: str) -> str:
    fixed = re.sub(r'(?<!\\)\\u(?![0-9a-fA-F]{4})', r"\\\\u", text)
    return re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r"\\\\", fixed)


def _fix_missing_commas(raw: str) -> str:
    keys = r'(?:id|summary|problem_latex|solution_latex|figure_tikz|problems)'
    fixed = re.sub(r"}\s*{", r"}, {", raw)
    fixed = re.sub(rf'(")\s*\n\s*("{keys}"\s*:)', r'", \2', fixed)
    fixed = re.sub(rf'([}}\]])\s*\n\s*("{keys}"\s*:)', r"\1, \2", fixed)
    return fixed


def _fix_unescaped_newlines(raw: str) -> str:
    result: List[str] = []
    in_string = False
    escaped = False
    for ch in raw:
        if escaped:
            result.append(ch)
            escaped = False
            continue
        if ch == "\\":
            result.append(ch)
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            result.append(ch)
            continue
        if in_string and ch == "\n":
            result.append(r"\n")
            continue
        if in_string and ch == "\t":
            result.append(r"\t")
            continue
        if in_string and ch == "\r":
            result.append(r"\r")
            continue
        result.append(ch)
    return "".join(result)


def _sanitize_control_chars(raw: str) -> str:
    return "".join(
        ch if (ch >= " " or ch in "\n\t\r") else " " for ch in raw
    )


def _close_unterminated_string(raw: str) -> str:
    in_string = False
    escaped = False
    for ch in raw:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
    if in_string:
        return raw + '"'
    return raw


def _balance_brackets(raw: str) -> str:
    stack: List[str] = []
    in_string = False
    escaped = False
    for ch in raw:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack and ((stack[-1] == "{" and ch == "}") or (stack[-1] == "[" and ch == "]")):
                stack.pop()
    suffix = ""
    for ch in reversed(stack):
        suffix += "}" if ch == "{" else "]"
    return raw + suffix


def _escape_stray_quotes(raw: str) -> str:
    result: List[str] = []
    in_string = False
    escaped = False
    i = 0
    while i < len(raw):
        ch = raw[i]
        if escaped:
            result.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\":
            result.append(ch)
            escaped = True
            i += 1
            continue
        if ch == '"':
            if in_string:
                j = i + 1
                while j < len(raw) and raw[j].isspace():
                    j += 1
                if j < len(raw) and raw[j] not in [",", "}", "]", ":"]:
                    result.append(r"\"")
                    i += 1
                    continue
                in_string = False
                result.append(ch)
                i += 1
                continue
            in_string = True
            result.append(ch)
            i += 1
            continue
        result.append(ch)
        i += 1
    return "".join(result)


def _load_json_lenient(raw: str) -> Dict[str, Any]:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(raw, strict=False)
    except json.JSONDecodeError:
        pass
    fixed = _sanitize_control_chars(raw)
    fixed = _fix_unescaped_newlines(fixed)
    fixed = _escape_stray_quotes(fixed)
    fixed = _fix_missing_commas(_escape_invalid_backslashes(fixed))
    fixed = _close_unterminated_string(fixed)
    fixed = _balance_brackets(fixed)
    return json.loads(fixed, strict=False)


def parse_response(text: str) -> List[Dict[str, Any]]:
    raw = _extract_json_block(text)
    data = _load_json_lenient(raw)
    problems = data.get("problems", [])
    if not isinstance(problems, list):
        raise ValueError("JSON 格式錯誤：problems 必須是陣列")
    return problems


def repair_json_with_model(text: str, model_name: str) -> str:
    model = genai.GenerativeModel(
        model_name,
        system_instruction=(
            "You fix broken JSON. Return ONLY valid JSON, no extra text."
        ),
        generation_config={"response_mime_type": "application/json"},
    )
    response = model.generate_content(
        [
            "以下內容不是有效 JSON。請只輸出修復後的 JSON：",
            text,
        ]
    )
    return _extract_json_block(get_response_text(response))


def get_response_text(response: Any) -> str:
    if getattr(response, "text", None):
        return response.text
    candidates = getattr(response, "candidates", []) or []
    parts: List[str] = []
    for cand in candidates:
        content = getattr(cand, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", []) or []:
            part_text = getattr(part, "text", None)
            if part_text:
                parts.append(part_text)
    if parts:
        return "\n".join(parts)
    raise ValueError("無法解析模型回應內容")


def _fallback_problem_from_text(text: str) -> List[Dict[str, Any]]:
    cleaned = text.strip()
    if not cleaned:
        cleaned = "（模型回傳空內容）"
    return [
        {
            "id": "",
            "summary": "",
            "problem_latex": cleaned,
            "solution_latex": "",
            "figure_tikz": "",
        }
    ]


def normalize_preview_text(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = re.sub(r"\$m([。.,\s])", r"m\1", line)
        if line.count("$") % 2 == 1:
            last_idx = line.rfind("$")
            line = line[:last_idx] + r"\$" + line[last_idx + 1 :]
        if "$" not in line and re.search(
            r"\\(frac|sqrt|text|log|sin|cos|tan|quad|left|right|begin|end)",
            line,
        ):
            if "\\\\" in line:
                line = f"$$\n{line}\n$$"
            else:
                line = f"${line}$"
        lines.append(line)
    return "\n".join(lines)


def format_options_vertical(text: str) -> str:
    if not re.search(r"\([A-E]\)", text):
        return text
    text = re.sub(r"\s*(\([A-E]\))", r"\n\1", text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    head_lines: List[str] = []
    option_lines: List[str] = []
    for line in lines:
        if re.match(r"^\([A-E]\)", line):
            option_lines.append(line)
        else:
            head_lines.append(line)
    if not option_lines:
        return text
    body = "\\\\\n".join(option_lines)
    if head_lines:
        return "\n".join(head_lines) + "\n" + body
    return body


def cleanup_latex_text(text: str) -> str:
    if not text:
        return text
    cleaned = _restore_latex_commands(text)
    cleaned = re.sub(r",(?=[A-Za-z])", ", ", cleaned)
    cleaned = re.sub(r",\s{2,}", ", ", cleaned)
    # Remove fill-in placeholders like (1) (2) ... at sentence end.
    cleaned = re.sub(r"([。．\.?？！!])\s*\(\s*\d+\s*\)\s*$", r"\1", cleaned)
    cleaned = re.sub(r"\(\s*\d+\s*\)\s*$", "", cleaned)
    cleaned = re.sub(r"\\text\{\s*\\\\\s*\}", r"\\\\", cleaned)
    cleaned = re.sub(r"\\text\s*\\\\+", r"\\\\", cleaned)
    cleaned = re.sub(r"\\text\{\s*\}", "", cleaned)

    def _unwrap_text(match: re.Match[str]) -> str:
        inner = match.group(1)
        if re.search(
            r"\\(frac|sqrt|begin|end|left|right|sum|int|sin|cos|tan|log|ln|cdot|times|vec|overline|underline)",
            inner,
        ):
            return match.group(0)
        return inner

    cleaned = re.sub(r"\\text\{([^{}]*)\}", _unwrap_text, cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def copy_to_clipboard(text: str, key: str) -> None:
    payload = json.dumps(text)
    components.html(
        f"""
        <script>
        navigator.clipboard.writeText({payload}).catch(function(){{}});
        </script>
        """,
        height=0,
        width=0,
        key=key,
    )


def _restore_latex_commands(text: str) -> str:
    # Fix common LaTeX commands that were turned into control chars by JSON escapes.
    fixed = text
    fixed = fixed.replace("\x0crac", r"\frac")
    fixed = fixed.replace("\x0c", r"\f")
    fixed = fixed.replace("\x08egin", r"\begin")
    fixed = fixed.replace("\x08ig", r"\big")
    fixed = fixed.replace("\right", r"\right")
    fixed = fixed.replace("\ttriangle", r"\triangle")
    fixed = fixed.replace("\ttext", r"\text")
    fixed = fixed.replace("\ttheta", r"\theta")
    fixed = fixed.replace("\times", r"\times")
    fixed = fixed.replace("\tfrac", r"\tfrac")
    fixed = fixed.replace("\t", r"\t")
    return fixed


def postprocess_problem(problem: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(problem)
    result["problem_latex"] = cleanup_latex_text(
        format_options_vertical(str(result.get("problem_latex", "")).strip())
    )
    result["solution_latex"] = cleanup_latex_text(
        str(result.get("solution_latex", "")).strip()
    )
    result["figure_tikz"] = str(result.get("figure_tikz", "")).strip()
    result["summary"] = cleanup_latex_text(str(result.get("summary", "")).strip())
    result["id"] = str(result.get("id", "")).strip()
    return result


def render_tikz(tikz_code: str, height: int = 360) -> None:
    code = tikz_code.strip()
    if not code:
        return
    if "\\begin{tikzpicture}" not in code:
        code = "\\begin{tikzpicture}\n" + code + "\n\\end{tikzpicture}"
    html = f"""
    <html>
      <head>
        <style>
          .tikzjax-container {{ overflow: auto; }}
        </style>
        <script src="https://cdn.jsdelivr.net/npm/tikzjax@0.12.0/tikzjax.js"></script>
      </head>
      <body>
        <div class="tikzjax-container">
          <script type="text/tikz">
{code}
          </script>
        </div>
      </body>
    </html>
    """
    components.html(html, height=height, scrolling=True)


def split_pdf_to_pages(file_path: str) -> List[str]:
    reader = PdfReader(file_path)
    page_paths: List[str] = []
    for idx, page in enumerate(reader.pages):
        writer = PdfWriter()
        writer.add_page(page)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=f"-p{idx+1}.pdf")
        with tmp:
            writer.write(tmp)
        page_paths.append(tmp.name)
    return page_paths


def generate_from_pdf_single(
    file_path: str,
    model_name: str,
    fallback_flash: str | None = None,
    max_retries: int = MAX_RETRIES,
    poll_interval_sec: int = POLL_INTERVAL_SEC,
    poll_timeout_sec: int = POLL_TIMEOUT_SEC,
    max_output_tokens: int | None = None,
) -> List[Dict[str, Any]]:
    file_obj = genai.upload_file(file_path, display_name=os.path.basename(file_path))
    active_file = wait_for_file_active(
        file_obj,
        poll_interval_sec=poll_interval_sec,
        poll_timeout_sec=poll_timeout_sec,
    )
    prompt = [
        active_file,
        "請抽取這份掃描 PDF 的數學題目與解答，依照指定 JSON 格式輸出。",
    ]
    generation_config = {
        "response_mime_type": "application/json",
        "temperature": 0.2,
    }
    if max_output_tokens:
        generation_config["max_output_tokens"] = max_output_tokens

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            model = genai.GenerativeModel(
                model_name,
                system_instruction=SYSTEM_PROMPT,
                generation_config=generation_config,
            )
            response = model.generate_content(prompt)
            response_text = get_response_text(response)
            try:
                return parse_response(response_text)
            except Exception:
                repaired = repair_json_with_model(response_text, model_name)
                try:
                    return parse_response(repaired)
                except Exception:
                    if fallback_flash and fallback_flash != model_name:
                        repaired = repair_json_with_model(
                            response_text, fallback_flash
                        )
                        try:
                            return parse_response(repaired)
                        except Exception:
                            return _fallback_problem_from_text(response_text)
                    return _fallback_problem_from_text(response_text)
        except gexc.ResourceExhausted as exc:
            last_exc = exc
            time.sleep(RETRY_BASE_SEC * (2**attempt))

    if fallback_flash:
        model = genai.GenerativeModel(
            fallback_flash,
            system_instruction=SYSTEM_PROMPT,
            generation_config=generation_config,
        )
        response = model.generate_content(prompt)
        return parse_response(get_response_text(response))

    raise last_exc or RuntimeError("處理失敗")


def generate_from_pdf(
    file_path: str,
    model_name: str,
    fallback_flash: str | None = None,
    max_retries: int = MAX_RETRIES,
    poll_interval_sec: int = POLL_INTERVAL_SEC,
    poll_timeout_sec: int = POLL_TIMEOUT_SEC,
    max_output_tokens: int | None = None,
    split_pages: bool = False,
) -> List[Dict[str, Any]]:
    if not split_pages:
        return generate_from_pdf_single(
            file_path=file_path,
            model_name=model_name,
            fallback_flash=fallback_flash,
            max_retries=max_retries,
            poll_interval_sec=poll_interval_sec,
            poll_timeout_sec=poll_timeout_sec,
            max_output_tokens=max_output_tokens,
        )

    page_paths = split_pdf_to_pages(file_path)
    all_problems: List[Dict[str, Any]] = []
    try:
        for page_path in page_paths:
            problems = generate_from_pdf_single(
                file_path=page_path,
                model_name=model_name,
                fallback_flash=fallback_flash,
                max_retries=max_retries,
                poll_interval_sec=poll_interval_sec,
                poll_timeout_sec=poll_timeout_sec,
                max_output_tokens=max_output_tokens,
            )
            all_problems.extend(problems)
    finally:
        for p in page_paths:
            try:
                os.remove(p)
            except OSError:
                pass
    return all_problems


def show_problem_card(problem: Dict[str, Any], idx: int) -> None:
    problem_id = problem.get("id") or f"未命名-{idx + 1}"
    summary = problem.get("summary", "")
    problem_latex = problem.get("problem_latex", "")
    solution_latex = problem.get("solution_latex", "")
    figure_tikz = problem.get("figure_tikz", "")

    with st.container(border=True):
        st.subheader(f"題目 {problem_id}")
        if summary:
            st.caption(f"摘要：{summary}")

        st.markdown("**題目 LaTeX（可編輯）**")
        updated_problem = st.text_area(
            f"題目 LaTeX {problem_id}",
            value=problem_latex,
            key=f"problem_latex_{idx}",
            height=180,
        )
        st.markdown("**題目預覽**")
        if updated_problem.strip():
            st.markdown(normalize_preview_text(updated_problem))
        st.markdown("**題目可複製內容**")
        st.code(updated_problem or "", language="latex")
        if st.button("一鍵複製題目", key=f"copy_problem_{idx}"):
            copy_to_clipboard(updated_problem or "", key=f"copy_problem_html_{idx}")
            st.toast("已複製題目 LaTeX", icon="📋")

        st.markdown("**解答 LaTeX（可編輯）**")
        updated_solution = st.text_area(
            f"解答 LaTeX {problem_id}",
            value=solution_latex,
            key=f"solution_latex_{idx}",
            height=180,
        )
        st.markdown("**解答預覽**")
        if updated_solution.strip():
            st.markdown(normalize_preview_text(updated_solution))
        st.markdown("**解答可複製內容**")
        st.code(updated_solution or "", language="latex")
        if st.button("一鍵複製解答", key=f"copy_solution_{idx}"):
            copy_to_clipboard(updated_solution or "", key=f"copy_solution_html_{idx}")
            st.toast("已複製解答 LaTeX", icon="📋")

        if figure_tikz:
            st.markdown("**圖形 TikZ**")
            st.code(figure_tikz, language="latex")
            st.markdown("**圖形預覽**")
            render_tikz(figure_tikz, height=320)


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="PDF 數學題目轉 LaTeX", layout="wide")
    st.title("PDF 數學題目轉 LaTeX（Gemini 1.5 Pro）")

    if "results" not in st.session_state:
        st.session_state.results = None
    if "api_key_valid" not in st.session_state:
        st.session_state.api_key_valid = False
    if "api_key_message" not in st.session_state:
        st.session_state.api_key_message = ""
    if "resolved_model" not in st.session_state:
        st.session_state.resolved_model = None
    if "available_models" not in st.session_state:
        st.session_state.available_models = []
    if "use_flash_fallback" not in st.session_state:
        st.session_state.use_flash_fallback = True
    if "fast_mode" not in st.session_state:
        st.session_state.fast_mode = False
    if "split_pages" not in st.session_state:
        st.session_state.split_pages = True

    with st.sidebar:
        st.header("設定")
        if st.session_state.available_models:
            selected = st.sidebar.selectbox(
                "選擇模型",
                options=st.session_state.available_models,
                index=st.session_state.available_models.index(
                    st.session_state.resolved_model
                )
                if st.session_state.resolved_model in st.session_state.available_models
                else 0,
            )
            st.session_state.resolved_model = selected
            st.sidebar.write(f"當前模型: {selected}")
        else:
            st.sidebar.write("當前模型: 尚未驗證")

        st.session_state.use_flash_fallback = st.sidebar.checkbox(
            "限流時自動改用 Flash 模型",
            value=st.session_state.use_flash_fallback,
        )
        st.session_state.fast_mode = st.sidebar.checkbox(
            "快速模式（Flash + 較短等待，準確度可能下降）",
            value=st.session_state.fast_mode,
        )
        st.session_state.split_pages = st.sidebar.checkbox(
            "多頁分段抽取（較慢但穩定）",
            value=st.session_state.split_pages,
        )
        st.sidebar.caption("預估時間：精準 40–120 秒/頁；快速 20–60 秒/頁（免費帳號）")
        api_key = st.text_input(
            "GOOGLE_API_KEY",
            type="password",
            value="",
            placeholder="輸入你的 API 金鑰",
        )
        st.caption("金鑰只存在本次 session，不會被寫入伺服器或檔案。")
        if st.button("驗證 API 金鑰"):
            if not api_key.strip():
                st.session_state.api_key_valid = False
                st.session_state.api_key_message = "請先輸入 API 金鑰"
            else:
                valid, msg = validate_api_key(api_key.strip())
                st.session_state.api_key_valid = valid
                st.session_state.api_key_message = msg or "API 金鑰有效"
        if st.session_state.api_key_message:
            if st.session_state.api_key_valid:
                st.success(st.session_state.api_key_message)
            else:
                st.error(st.session_state.api_key_message)

        uploaded_file = st.file_uploader(
            "上傳掃描 PDF",
            type=["pdf"],
            accept_multiple_files=False,
        )

    can_process = st.session_state.api_key_valid and uploaded_file is not None
    if st.button(
        "開始抽取",
        type="primary",
        disabled=not can_process,
        help="請先驗證 API 金鑰並上傳 PDF",
    ):
        if uploaded_file.size > MAX_PDF_SIZE_BYTES:
            st.error("檔案過大，請上傳小於 50MB 的 PDF")
            return

        try:
            configure_genai(api_key.strip())
            with st.spinner("上傳檔案並處理中，請稍候..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp_path = tmp.name

                try:
                    model_name = st.session_state.resolved_model
                    if not model_name:
                        raise RuntimeError("尚未選擇模型，請先驗證 API 金鑰")
                    flash_name = None
                    if st.session_state.use_flash_fallback:
                        flash_name = resolve_flash_model(
                            st.session_state.available_models
                        )
                    if st.session_state.fast_mode:
                        model_name = resolve_flash_model(
                            st.session_state.available_models
                        )
                    problems = generate_from_pdf(
                        tmp_path,
                        model_name,
                        fallback_flash=flash_name,
                        max_retries=FAST_MAX_RETRIES
                        if st.session_state.fast_mode
                        else MAX_RETRIES,
                        poll_interval_sec=FAST_POLL_INTERVAL_SEC
                        if st.session_state.fast_mode
                        else POLL_INTERVAL_SEC,
                        poll_timeout_sec=FAST_POLL_TIMEOUT_SEC
                        if st.session_state.fast_mode
                        else POLL_TIMEOUT_SEC,
                        max_output_tokens=FAST_MAX_OUTPUT_TOKENS
                        if st.session_state.fast_mode
                        else ACCURATE_MAX_OUTPUT_TOKENS,
                        split_pages=st.session_state.split_pages,
                    )
                finally:
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

            st.session_state.results = [postprocess_problem(p) for p in problems]
            st.success("處理完成")
        except gexc.ResourceExhausted:
            st.error("已達 API 速率限制，請稍後再試")
        except gexc.InvalidArgument as exc:
            st.error(f"檔案或請求格式錯誤：{exc}")
        except TimeoutError as exc:
            st.error(str(exc))
        except Exception as exc:  # noqa: BLE001
            st.error(f"處理失敗：{exc}")

    if st.session_state.results:
        st.subheader("抽取結果")
        for idx, problem in enumerate(st.session_state.results):
            show_problem_card(problem, idx)
    else:
        st.info("上傳 PDF 並開始抽取後，結果會顯示在這裡。")


if __name__ == "__main__":
    main()
