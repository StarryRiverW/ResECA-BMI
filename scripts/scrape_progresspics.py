"""
从 MyProgressPics 的公开页面抓取原始图片和标题信息

把网页、图片、身高体重标签落到本地
后续的 MediaPipe 脚本会继续做人脸裁剪和质量筛选

输出：
  data/raw_pages/*.html
  data/raw_images/*.jpg|png|webp
  data/metadata_raw.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm


BASE_URL = "https://myprogresspics.com/"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36"
)


@dataclass
class ProgressRecord:
    # 原始阶段尽量多留字段，后面清洗时可以追到每个样本的来源
    post_id: str
    source_url: str
    title: str
    gender: str
    age: str
    height_raw: str
    height_m: str
    weight_before_raw: str
    weight_after_raw: str
    weight_before_kg: str
    weight_after_kg: str
    bmi_before: str
    bmi_after: str
    image_url: str
    local_image_path: str
    parse_status: str
    notes: str


def kg_from_lbs(value: float) -> float:
    return value * 0.45359237


def bmi(weight_kg: float, height_m: float) -> float:
    return weight_kg / (height_m * height_m)


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_gender(text: str) -> str:
    # 标题有时写完整单词，有时写 M/F，两个格式都兼容一下
    if re.search(r"\b(female|woman|women)\b", text, re.I):
        return "F"
    if re.search(r"\b(male|man|men)\b", text, re.I):
        return "M"
    match = re.search(r"\b([MF])\s*/\s*(\d{1,2})?\s*/", text, re.I)
    return match.group(1).upper() if match else ""


def parse_age(text: str) -> str:
    # 常见格式类似 F/25/5'6"，年龄通常夹在性别和身高之间
    match = re.search(r"\b[MF]\s*/\s*(\d{1,2})\s*/", text, re.I)
    return match.group(1) if match else ""


def parse_height(text: str) -> tuple[str, str]:
    # 标题里如果有 cm，优先用公制；没有再尝试英尺英寸格式
    cm_matches = re.findall(r"(\d{3})\s*cm\b", text, re.I)
    plausible_cm = [int(value) for value in cm_matches if 130 <= int(value) <= 220]
    if plausible_cm:
        cm = plausible_cm[-1]
        return f"{cm}cm", f"{cm / 100:.4f}"

    ft_match = re.search(r"(\d)\s*(?:'|ft|feet)\s*(\d{1,2})?\s*(?:\"|in|inch|inches)?", text, re.I)
    if ft_match:
        feet = int(ft_match.group(1))
        inches = int(ft_match.group(2) or 0)
        height_m = (feet * 12 + inches) * 0.0254
        # 身高范围也做一次限制，避免把体重或页码误识别成身高
        if 1.3 <= height_m <= 2.2:
            return f"{feet}'{inches}\"", f"{height_m:.4f}"

    return "", ""


def parse_weights(text: str) -> tuple[str, str, str, str]:
    # 常见标题会写成“before -> after”，先按成对体重解析
    arrow_pattern = re.compile(
        r"(\d+(?:\.\d+)?)\s*(lbs?|pounds?|kg|kgs|kilograms?)"
        r"\s*(?:->|>|to|-|\u2192)\s*"
        r"(\d+(?:\.\d+)?)\s*(lbs?|pounds?|kg|kgs|kilograms?)?",
        re.I,
    )
    match = arrow_pattern.search(text)
    if match:
        before = float(match.group(1))
        before_unit = match.group(2).lower()
        after = float(match.group(3))
        after_unit = (match.group(4) or match.group(2)).lower()
        before_kg = kg_from_lbs(before) if before_unit.startswith(("lb", "pound")) else before
        after_kg = kg_from_lbs(after) if after_unit.startswith(("lb", "pound")) else after
        return (
            f"{before:g}{match.group(2)}",
            f"{after:g}{match.group(4) or match.group(2)}",
            f"{before_kg:.3f}",
            f"{after_kg:.3f}",
        )

    # 只有一个体重时也先留下，后面会按可用字段判断能不能入库
    single_pattern = re.compile(r"(\d+(?:\.\d+)?)\s*(lbs?|pounds?|kg|kgs|kilograms?)", re.I)
    singles = single_pattern.findall(text)
    if singles:
        value = float(singles[-1][0])
        unit = singles[-1][1].lower()
        value_kg = kg_from_lbs(value) if unit.startswith(("lb", "pound")) else value
        return "", f"{value:g}{singles[-1][1]}", "", f"{value_kg:.3f}"

    return "", "", "", ""


def page_url(page: int) -> str:
    return BASE_URL if page <= 1 else f"{BASE_URL}?page={page}"


def request_text(session: requests.Session, url: str, timeout: int) -> str:
    # 所有请求统一走这个入口，超时和 HTTP 错误都在这里抛出
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    return response.text


def find_progress_links(html: str) -> list[tuple[str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    links: list[tuple[str, str]] = []
    seen: set[str] = set()
    # 列表页里可能有重复链接，先去重再放进待抓取队列
    for anchor in soup.find_all("a", href=True):
        href = urljoin(BASE_URL, anchor["href"])
        if "/progress-pics/" not in href or href in seen:
            continue
        seen.add(href)
        links.append((href, clean_text(anchor.get_text(" ", strip=True))))
    return links


def post_id_from_url(url: str) -> str:
    match = re.search(r"/progress-pics/(\d+)", url)
    if match:
        return match.group(1)
    # 万一 URL 结构变了，就用 hash 生成一个稳定 id
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def find_title(html: str, fallback: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    # h1 最像用户看到的标题；没有 h1 时再退回网页 title 或列表文本
    h1 = soup.find("h1")
    if h1:
        return clean_text(h1.get_text(" ", strip=True))
    if soup.title and soup.title.string:
        return clean_text(soup.title.string)
    return fallback


def find_main_image(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    # 先找社交分享图，一般就是详情页主图
    for prop in ("og:image", "twitter:image"):
        meta = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
        if meta and meta.get("content") and "/storage/images/" in meta["content"]:
            return urljoin(BASE_URL, meta["content"])

    # meta 没找到时，再从页面 img 标签里找站点上传图片
    for image in soup.find_all("img"):
        src = image.get("src") or image.get("data-src")
        if src and "/storage/images/" in src:
            return urljoin(BASE_URL, src)
    return ""


def image_extension(url: str, content_type: str) -> str:
    # 优先信任 URL 后缀，后缀缺失时再看响应头
    suffix = Path(urlparse(url).path).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
        return ".jpg" if suffix == ".jpeg" else suffix
    if "png" in content_type:
        return ".png"
    if "webp" in content_type:
        return ".webp"
    return ".jpg"


def download_image(session: requests.Session, url: str, output_stem: Path, timeout: int) -> Path:
    # 文件名用 post_id，扩展名按真实图片类型补上
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    extension = image_extension(url, response.headers.get("Content-Type", ""))
    output_path = output_stem.with_suffix(extension)
    output_path.write_bytes(response.content)
    return output_path


def build_record(
    *,
    post_id: str,
    source_url: str,
    title: str,
    image_url: str,
    image_path: Path | None,
) -> ProgressRecord:
    # 先从标题里拆字段，网页正文结构变化时标题通常还比较稳定
    gender = parse_gender(title)
    age = parse_age(title)
    height_raw, height_m_text = parse_height(title)
    weight_before_raw, weight_after_raw, weight_before_kg_text, weight_after_kg_text = parse_weights(title)

    status = "ok"
    notes: list[str] = []
    bmi_before_text = ""
    bmi_after_text = ""

    # 原始爬取阶段不直接丢数据，只把缺失原因记下来，方便之后回查
    if not height_m_text:
        status = "incomplete"
        notes.append("height_not_found")
    if not weight_before_kg_text and not weight_after_kg_text:
        status = "incomplete"
        notes.append("weight_not_found")
    if not image_url:
        status = "incomplete"
        notes.append("image_not_found")

    if height_m_text:
        height_m = float(height_m_text)
        # BMI 在这里顺手算好，后面裁脸时就不用重新解析标题
        if weight_before_kg_text:
            bmi_before_text = f"{bmi(float(weight_before_kg_text), height_m):.3f}"
        if weight_after_kg_text:
            bmi_after_text = f"{bmi(float(weight_after_kg_text), height_m):.3f}"

    return ProgressRecord(
        post_id=post_id,
        source_url=source_url,
        title=title,
        gender=gender,
        age=age,
        height_raw=height_raw,
        height_m=height_m_text,
        weight_before_raw=weight_before_raw,
        weight_after_raw=weight_after_raw,
        weight_before_kg=weight_before_kg_text,
        weight_after_kg=weight_after_kg_text,
        bmi_before=bmi_before_text,
        bmi_after=bmi_after_text,
        image_url=image_url,
        local_image_path=str(image_path) if image_path else "",
        parse_status=status,
        notes=";".join(notes),
    )


def write_csv(path: Path, records: Iterable[ProgressRecord]) -> None:
    # utf-8-sig 方便 Excel 直接打开中文或特殊字符不乱码
    fieldnames = list(ProgressRecord.__dataclass_fields__.keys())
    rows = [asdict(record) for record in records]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_existing_records(path: Path) -> list[ProgressRecord]:
    if not path.exists():
        return []
    fields = ProgressRecord.__dataclass_fields__
    # 续跑时只读定义过的字段，旧 csv 多出来的列不会影响脚本
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return [ProgressRecord(**{field: row.get(field, "") for field in fields}) for row in reader]


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape MyProgressPics images and BMI labels.")
    parser.add_argument("--pages", type=int, default=1, help="number of listing pages to crawl")
    parser.add_argument("--max-items", type=int, default=30, help="maximum detail pages to process")
    parser.add_argument("--output-dir", default="data", help="raw data output directory")
    parser.add_argument("--sleep", type=float, default=1.0, help="seconds between requests")
    parser.add_argument("--timeout", type=int, default=30, help="request timeout in seconds")
    parser.add_argument("--skip-images", action="store_true", help="only save metadata, do not download images")
    parser.add_argument("--resume", action="store_true", help="append to existing metadata_raw.csv and skip existing post ids")
    parser.add_argument("--checkpoint-every", type=int, default=10, help="write metadata every N detail pages")
    parser.add_argument("--time-limit-minutes", type=float, default=0, help="stop crawling after N minutes; 0 means no limit")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    raw_pages_dir = output_dir / "raw_pages"
    raw_images_dir = output_dir / "raw_images"
    # html 和图片分开放，解析失败时也能回到原网页核对
    raw_pages_dir.mkdir(parents=True, exist_ok=True)
    raw_images_dir.mkdir(parents=True, exist_ok=True)

    # time limit 是给长时间爬取留的刹车，不设置时就按页数跑完
    start_time = time.monotonic()
    deadline = start_time + args.time_limit_minutes * 60 if args.time_limit_minutes > 0 else None

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    detail_links: list[tuple[str, str]] = []
    seen_urls: set[str] = set()
    for page in range(1, args.pages + 1):
        if deadline and time.monotonic() >= deadline:
            break
        # 先扫列表页拿详情页链接，详情页里的字段再逐条解析
        html = request_text(session, page_url(page), args.timeout)
        (raw_pages_dir / f"listing_{page:03d}.html").write_text(html, encoding="utf-8")
        for href, text in find_progress_links(html):
            if href not in seen_urls:
                seen_urls.add(href)
                detail_links.append((href, text))
        time.sleep(args.sleep)

    metadata_path = output_dir / "metadata_raw.csv"
    # 断点续跑时先读旧表，已经处理过的 post_id 不再重复请求
    records: list[ProgressRecord] = read_existing_records(metadata_path) if args.resume else []
    processed_ids = {record.post_id for record in records}

    for href, list_text in tqdm(detail_links[: args.max_items], desc="detail pages"):
        if deadline and time.monotonic() >= deadline:
            break
        post_id = post_id_from_url(href)
        if post_id in processed_ids:
            continue

        try:
            # 详情页负责补全标题和主图，列表页文字只作为兜底
            html = request_text(session, href, args.timeout)
            (raw_pages_dir / f"{post_id}.html").write_text(html, encoding="utf-8")
            title = find_title(html, list_text)
            image_url = find_main_image(html)
            image_path = None
            if image_url and not args.skip_images:
                # 图片先原样保存，后面裁脸时再统一做尺寸和质量控制
                image_path = download_image(session, image_url, raw_images_dir / post_id, args.timeout)
            records.append(
                build_record(
                    post_id=post_id,
                    source_url=href,
                    title=title,
                    image_url=image_url,
                    image_path=image_path,
                )
            )
        except Exception as exc:  # noqa: BLE001 - 单个页面失败时先记下来，别让整批爬取中断
            records.append(
                ProgressRecord(
                    post_id=post_id,
                    source_url=href,
                    title=list_text,
                    gender=parse_gender(list_text),
                    age=parse_age(list_text),
                    height_raw="",
                    height_m="",
                    weight_before_raw="",
                    weight_after_raw="",
                    weight_before_kg="",
                    weight_after_kg="",
                    bmi_before="",
                    bmi_after="",
                    image_url="",
                    local_image_path="",
                    parse_status="error",
                    notes=repr(exc),
                )
            )

        processed_ids.add(post_id)
        time.sleep(args.sleep)
        if args.checkpoint_every > 0 and len(records) % args.checkpoint_every == 0:
            # 分批写 csv，爬到一半中断时也不至于从头开始
            write_csv(metadata_path, records)

    write_csv(metadata_path, records)
    ok_count = sum(1 for record in records if record.parse_status == "ok")
    print(f"Saved {len(records)} raw records to {metadata_path}; ok={ok_count}.")


if __name__ == "__main__":
    main()
