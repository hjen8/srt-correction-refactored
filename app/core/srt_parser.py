"""
srt_parser.py — SRT 解析、分段與合併模組
"""
import re

def parse_blocks(srt_text: str) -> list[str]:
    """將 SRT 文字拆分為字幕區塊列表。"""
    raw_blocks = re.split(r"\n{2,}", srt_text.strip())
    return [b.strip() for b in raw_blocks if b.strip()]

def split_chunks(blocks: list[str], chunk_size: int) -> list[list[str]]:
    """將字幕區塊均分為若干段。"""
    if chunk_size <= 0:
        return []
    return [blocks[i: i + chunk_size] for i in range(0, len(blocks), chunk_size)]

def strip_markdown_fence(text: str) -> str:
    """移除模型可能回傳的 Markdown code fence。"""
    text = re.sub(r"^```[^\n]*\n", "", text.strip())
    text = re.sub(r"\n```$", "", text.strip())
    return text.strip()

def extract_text_only(blocks: list[str]) -> tuple[str, dict[str, str]]:
    """
    從 SRT 區塊提取純文字（去除時間軸）。
    回傳：(傳給模型的文字字串, {序號: 時間軸} 對照表)
    """
    timestamp_map = {}
    text_parts = []
    for block in blocks:
        lines = block.strip().splitlines()
        if not lines:
            continue
        seq = lines[0].strip()
        if len(lines) >= 3 and "-->" in lines[1]:
            # 標準 SRT 格式：序號、時間軸、文字
            timestamp_map[seq] = lines[1].strip()
            text = "\n".join(lines[2:]).strip()
        elif len(lines) >= 2:
            # 缺少時間軸的異常格式，盡力處理
            timestamp_map[seq] = ""
            text = "\n".join(lines[1:]).strip()
        else:
            continue
        text_parts.append(f"[{seq}]\n{text}")
    return "\n\n".join(text_parts), timestamp_map

def reassemble_srt(original_blocks: list[str], corrected_text: str, timestamp_map: dict[str, str]) -> list[str]:
    """
    將模型回傳的 [序號]\n文字 格式，與原始時間軸合併，重建完整 SRT 區塊。
    若某序號未出現在模型輸出中，保留原始區塊。
    """
    # 解析模型輸出的 [N]\n文字 格式
    corrected_map = {}
    pattern = re.compile(r'\[(\d+)\]\s*\n(.*?)(?=\n\s*\[\d+\]|\Z)', re.DOTALL)
    for m in pattern.finditer(strip_markdown_fence(corrected_text)):
        corrected_map[m.group(1).strip()] = m.group(2).strip()

    result = []
    for block in original_blocks:
        lines = block.strip().splitlines()
        if not lines:
            continue
        seq = lines[0].strip()
        timestamp = timestamp_map.get(seq, "")
        if seq in corrected_map and timestamp:
            result.append(f"{seq}\n{timestamp}\n{corrected_map[seq]}")
        else:
            # 找不到對應序號或無時間軸，保留原始
            result.append(block.strip())
    return result
