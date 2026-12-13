"""Polite, batched sitemap ingestion with checkpoint/resume, daily diffs, and image support."""

from __future__ import annotations

import asyncio
import hashlib
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from app import db
from app.config import Settings
from app.llm import RateLimitedLLMClient

BOT_USER_AGENT = "AI-Tech-Consultant-KnowledgeBrain/1.0 (polite-crawler)"


def compute_content_hash(title: str, content: str, image_notes: str) -> str:
    """Compute stable SHA-256 hash so unchanged pages are skipped on re-ingest."""
    payload = f"{title}\n---\n{content}\n---\n{image_notes}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_sitemap_xml(xml_text: str) -> tuple[list[str], list[dict[str, str]]]:
    """Parse a sitemap XML document.

    Returns:
        (child_sitemaps, url_entries) where url_entries contain {'url', 'lastmod'}.
    """
    stripped = xml_text.lstrip()
    if stripped.lower().startswith(("<!doctype", "<html")):
        raise ValueError(
            "Target URL returned HTML instead of sitemap XML (possible bot block or wrong URL)."
        )
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"Target URL did not return valid sitemap XML: {exc}") from exc
    child_sitemaps: list[str] = []
    url_entries: list[dict[str, str]] = []

    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag == "sitemap":
            loc = _find_child_text(elem, "loc")
            if loc:
                child_sitemaps.append(loc)
        elif tag == "url":
            loc = _find_child_text(elem, "loc")
            lastmod = _find_child_text(elem, "lastmod")
            if loc:
                url_entries.append({"url": loc, "lastmod": lastmod})

    return child_sitemaps, url_entries


def _find_child_text(element: ET.Element, child_name: str) -> str:
    for child in element:
        if child.tag.split("}")[-1].lower() == child_name:
            return (child.text or "").strip()
    return ""


async def discover_sitemap_urls(
    sitemap_url: str,
    *,
    crawl_delay: float,
    max_sitemaps: int = 15,
) -> list[dict[str, str]]:
    """Fetch a sitemap (and nested sitemapindex files) politely."""
    visited: set[str] = set()
    queue: list[str] = [sitemap_url]
    discovered: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(20.0),
        follow_redirects=True,
        headers={"User-Agent": BOT_USER_AGENT},
    ) as client:
        while queue and len(visited) < max_sitemaps:
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)

            resp = await client.get(current)
            resp.raise_for_status()
            children, urls = parse_sitemap_xml(resp.text)

            for child in children:
                if child not in visited:
                    queue.append(child)
            for item in urls:
                if item["url"] not in seen_urls:
                    seen_urls.add(item["url"])
                    discovered.append(item)

            if queue and crawl_delay > 0:
                await asyncio.sleep(crawl_delay)

    return discovered


def extract_page_parts(
    html: str, base_url: str, max_images: int
) -> tuple[str, str, str, list[str], list[str]]:
    """Extract title, meta description, clean text, image alt texts, and image URLs."""
    soup = BeautifulSoup(html, "html.parser")

    for noisy in soup(["script", "style", "noscript", "svg"]):
        noisy.decompose()

    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    meta_tag = soup.find("meta", attrs={"name": "description"})
    meta_desc = (meta_tag.get("content") or "").strip() if meta_tag else ""

    text_blocks = [
        line.strip()
        for line in soup.get_text(separator="\n").splitlines()
        if line.strip()
    ]
    clean_text = "\n".join(text_blocks)[:15000]

    alt_notes: list[str] = []
    image_urls: list[str] = []
    for img in soup.find_all("img"):
        alt = (img.get("alt") or "").strip()
        src = (img.get("src") or "").strip()
        if alt:
            alt_notes.append(f"Image alt: {alt}")
        if src and len(image_urls) < max_images:
            abs_url = urljoin(base_url, src)
            if abs_url not in image_urls:
                image_urls.append(abs_url)

    return title, meta_desc, clean_text, alt_notes, image_urls


async def run_sitemap_ingest(
    settings: Settings,
    llm_client: RateLimitedLLMClient,
    *,
    sitemap_url: str | None = None,
    max_pages: int | None = None,
    batch_size: int = 5,
    resume: bool = True,
    describe_images: bool = True,
) -> dict[str, Any]:
    """Ingest sitemap URLs in polite batches with checkpoint/resume and diff tracking."""
    target_sitemap = (sitemap_url or settings.default_sitemap_url).strip()
    cap = settings.max_ingest_pages if max_pages is None else max_pages
    batch_size = max(1, min(batch_size, 25))

    resumed_job = db.get_resumable_job(settings.db_path, target_sitemap) if resume else None

    if resumed_job:
        job_id = int(resumed_job["id"])
        entries: list[dict[str, str]] = resumed_job["discovered_urls"]
        start_idx = int(resumed_job["processed_count"])
        added = int(resumed_job["added_count"])
        updated = int(resumed_job["updated_count"])
        unchanged = int(resumed_job["unchanged_count"])
        failed = int(resumed_job["failed_count"])
        was_capped = bool(resumed_job["was_capped"])
    else:
        all_entries = await discover_sitemap_urls(
            target_sitemap, crawl_delay=settings.crawl_delay_seconds
        )
        was_capped = cap > 0 and len(all_entries) > cap
        entries = all_entries[:cap] if cap > 0 else all_entries
        job_id = db.create_ingest_job(settings.db_path, target_sitemap, entries, was_capped)
        start_idx = 0
        added = updated = unchanged = failed = 0

    processed = start_idx

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(20.0),
        follow_redirects=True,
        headers={"User-Agent": BOT_USER_AGENT},
    ) as http_client:
        for batch_start in range(start_idx, len(entries), batch_size):
            batch = entries[batch_start : batch_start + batch_size]
            for entry in batch:
                page_url = entry["url"]
                try:
                    resp = await http_client.get(page_url)
                    resp.raise_for_status()
                    title, meta_desc, clean_text, alt_notes, img_urls = extract_page_parts(
                        resp.text,
                        page_url,
                        max_images=settings.max_images_per_page if describe_images else 0,
                    )

                    vision_notes: list[str] = []
                    for img_url in img_urls:
                        caption = await llm_client.describe_image_url(img_url, page_title=title)
                        if caption:
                            vision_notes.append(f"Image ({img_url}): {caption}")

                    combined_image_notes = "\n".join(alt_notes + vision_notes)
                    content_hash = compute_content_hash(
                        title, clean_text, combined_image_notes
                    )

                    change = db.upsert_page(
                        settings.db_path,
                        url=page_url,
                        sitemap_url=target_sitemap,
                        title=title,
                        meta_description=meta_desc,
                        content=clean_text,
                        image_notes=combined_image_notes,
                        content_hash=content_hash,
                        lastmod=entry.get("lastmod", ""),
                    )
                    if change == "added":
                        added += 1
                        db.record_ingest_diff(settings.db_path, job_id, page_url, "added")
                    elif change == "updated":
                        updated += 1
                        db.record_ingest_diff(settings.db_path, job_id, page_url, "updated")
                    else:
                        unchanged += 1
                except Exception as exc:
                    failed += 1
                    db.update_ingest_checkpoint(
                        settings.db_path,
                        job_id,
                        status="running",
                        last_error=f"{page_url}: {exc}"[:300],
                    )

                processed += 1
                if settings.crawl_delay_seconds > 0:
                    await asyncio.sleep(settings.crawl_delay_seconds)

            # Save checkpoint after each batch completes.
            db.update_ingest_checkpoint(
                settings.db_path,
                job_id,
                status="running",
                processed_count=processed,
                added_count=added,
                updated_count=updated,
                unchanged_count=unchanged,
                failed_count=failed,
            )

    # Only mark removed pages when we scanned the full uncapped sitemap cleanly.
    removed_urls: list[str] = []
    if not was_capped and failed == 0:
        active_set = {e["url"] for e in entries}
        removed_urls = db.mark_removed_pages(settings.db_path, target_sitemap, active_set)
        for rem_url in removed_urls:
            db.record_ingest_diff(settings.db_path, job_id, rem_url, "removed")

    db.update_ingest_checkpoint(
        settings.db_path,
        job_id,
        status="completed",
        processed_count=processed,
        added_count=added,
        updated_count=updated,
        unchanged_count=unchanged,
        removed_count=len(removed_urls),
        failed_count=failed,
    )

    return {
        "job_id": job_id,
        "sitemap_url": target_sitemap,
        "resumed": bool(resumed_job),
        "was_capped": was_capped,
        "total_in_job": len(entries),
        "processed": processed,
        "added": added,
        "updated": updated,
        "unchanged": unchanged,
        "removed": len(removed_urls),
        "failed": failed,
    }


def ingest_manual_page(
    settings: Settings,
    *,
    url: str,
    title: str,
    content: str,
    meta_description: str = "",
    image_notes: str = "",
) -> dict[str, str]:
    """Insert or update a single page directly (handy for offline tests or docs)."""
    content_hash = compute_content_hash(title, content, image_notes)
    change = db.upsert_page(
        settings.db_path,
        url=url,
        sitemap_url="manual",
        title=title,
        meta_description=meta_description,
        content=content,
        image_notes=image_notes,
        content_hash=content_hash,
    )
    return {"url": url, "change": change, "content_hash": content_hash}
