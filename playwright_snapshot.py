#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
playwright_snapshot.py

End-to-end Playwright snapshot tool for Agent state capture.

Two usage modes:

1. Command line mode:
   Outputs JSON with:
   - meta: url, title, timestamp
   - screenshot: { mime, base64 } OR { path } depending on base64_mode
   - elements: list of interactive elements { index, tag, text, attributes, css_path, bbox }
   - markdown: simplified markdown with [i_xxx] markers

2. Programmatic mode (import as module):
   Call `snapshot_existing_page(page)` to capture snapshot from existing Playwright Page object.
   Returns dict with:
   - meta: url, title, timestamp
   - markdown: simplified markdown with [i_xxx] markers
   - elements: list of interactive elements with _index fields
   - screenshot_bytes: raw PNG bytes
   - html: original HTML content
   - title: page title
   - url: page URL

Dependencies:
  pip install playwright beautifulsoup4 lxml
  playwright install

Command line usage:
  python playwright_snapshot.py --url "https://example.com" --out snapshot.json
  i.e. python playwright_snapshot.py --url "https://arxiv.org/abs/2505.09388" --out example_snapshot.json
  i.e. python playwright_snapshot.py --url "https://zh.wikipedia.org/wiki/Wikipedia:%E9%A6%96%E9%A1%B5" --out example_snapshot.json

  # headless by default; add --headed to see browser.

Programmatic usage:
  from playwright_snapshot import snapshot_existing_page
  result = await snapshot_existing_page(page, full_page=True, wait_after_load=500)

Author: Zhengxu Shi
"""

import asyncio
import argparse
import base64
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

from bs4 import BeautifulSoup
from bs4.element import Tag

# Playwright import
try:
    from playwright.async_api import async_playwright, Page, Frame
except Exception as e:
    print("Missing Playwright. Install with: pip install playwright && playwright install", file=sys.stderr)
    raise


# --------- Utilities ----------

def stable_index(prefix: str, *parts: str) -> str:
    h = hashlib.sha1("||".join(parts).encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{h}"


SAFE_ATTRS = ["id", "name", "value", "type", "placeholder", "role", "href", "title", "alt", "aria-label", "class",
              "rel"]
AD_REGEX = re.compile(r"\b(ad|ads|sponsor|banner|promo|tracking|cookie|subscribe)\b", re.I)

# --------- Browser-side JS helper (evaluated on page) ----------

PAGE_SCAN_JS = r"""
(() => {
  // helper to compute a CSS path for an element (simple, readable)
  function cssPath(el) {
    if (!(el instanceof Element)) return null;
    const parts = [];
    while (el && el.nodeType === Node.ELEMENT_NODE && el.tagName.toLowerCase() !== 'html') {
      let part = el.tagName.toLowerCase();
      if (el.id) {
        part += '#' + el.id;
        parts.unshift(part);
        break; // ID is assumed unique enough
      } else {
        if (el.className && typeof el.className === 'string') {
          const cls = el.className.split(/\s+/).filter(Boolean).slice(0,3).join('.');
          if (cls) part += '.' + cls;
        }
        // nth-of-type fallback
        const parent = el.parentElement;
        if (parent) {
          const siblings = Array.from(parent.children).filter(e => e.tagName === el.tagName);
          if (siblings.length > 1) {
            const idx = siblings.indexOf(el) + 1;
            part += `:nth-of-type(${idx})`;
          }
        }
      }
      parts.unshift(part);
      el = el.parentElement;
    }
    return parts.join(' > ');
  }

  function extractAttributes(el) {
    const out = {};
    if (!(el instanceof Element)) return out;
    for (let i = 0; i < el.attributes.length; i++) {
      const a = el.attributes[i];
      // include only concise attributes
      if (['id','name','type','placeholder','role','href','title','alt','aria-label','class','value'].includes(a.name)) {
        out[a.name] = a.value;
      }
    }
    return out;
  }

  function isVisible(el) {
    try {
      const style = window.getComputedStyle(el);
      if (style && (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity) === 0)) return false;
      const rect = el.getBoundingClientRect();
      if (rect.width === 0 && rect.height === 0) return false;
      return true;
    } catch (e) {
      return false;
    }
  }

  function candidateFilter(el) {
    if (!(el instanceof Element)) return false;
    const tag = el.tagName.toLowerCase();
    if (['button','input','textarea','select','option','a','summary'].includes(tag)) {
      if (tag === 'a' && !el.getAttribute('href') && !el.getAttribute('role')) {
        return false;
      }
      return isVisible(el);
    }
    // interactive attributes
    if (el.hasAttribute('onclick') || el.hasAttribute('contenteditable') || el.getAttribute('role')) {
      return isVisible(el);
    }
    // classes hint
    const cls = (el.className || '').toLowerCase();
    if (/(btn|button|link|toggle|submit|close|menu|nav|action)/i.test(cls)) {
      return isVisible(el);
    }
    return false;
  }

  // attempt to traverse open shadow roots too (best-effort)
  function deepQuery(root) {
    const els = [];
    const stack = [root];
    while (stack.length) {
      const node = stack.shift();
      try {
        const children = node.querySelectorAll ? Array.from(node.querySelectorAll('*')) : [];
        for (const c of children) {
          if (candidateFilter(c)) els.push(c);
          // if element has open shadow root, traverse it
          if (c.shadowRoot) {
            stack.push(c.shadowRoot);
          }
        }
      } catch (e) {
        // ignore
      }
    }
    return els;
  }

  const rootCandidates = deepQuery(document);
  // map to serializable objects
  const out = rootCandidates.map(el => {
    const rect = el.getBoundingClientRect ? el.getBoundingClientRect() : {x:0,y:0,width:0,height:0};
    // convert to page coordinates (account for scroll)
    const pageX = Math.round((rect.left || rect.x || 0) + (window.scrollX || 0));
    const pageY = Math.round((rect.top  || rect.y || 0) + (window.scrollY || 0));
    return {
      tag: el.tagName.toLowerCase(),
      text: (el.innerText || el.value || el.getAttribute('aria-label') || '').trim().slice(0,200),
      attrs: extractAttributes(el),
      css_path: cssPath(el),
      bbox: { x: pageX, y: pageY, width: Math.round(rect.width), height: Math.round(rect.height) }
    };
  });
  return out;
})();
"""




"""
--------- Programmatic mode ----------                         
"""
async def snapshot_existing_page(
        page: Page,
        full_page: bool = True,
        wait_after_load: int = 500
) -> Dict[str, Any]:
    """
    Capture snapshot using an already existing Playwright Page (no browser restart).
    Returns a dict with markdown summary + filtered elements ready for LLM prompts.
    """
    raw = await _snapshot_page(page, full_page=full_page, wait_after_load=wait_after_load)
    html = raw["html"]
    screenshot_bytes = raw["screenshot_bytes"]
    title = raw["title"]
    url = raw["url"]
    raw_elements = raw.get("elements", [])

    elements = filter_and_dedupe_elements(raw_elements)
    sanitized = sanitize_html_for_markdown(html)
    markdown = dom_to_markdown(sanitized, elements)
    meta = {
        "url": url,
        "title": title,
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }

    return {
        "meta": meta,
        "markdown": markdown,
        "elements": elements,
        "screenshot_bytes": screenshot_bytes,
        "html": html,
        "title": title,
        "url": url,
    }


async def _snapshot_page(page: Page, full_page: bool, wait_after_load: int) -> Dict[str, Any]:
    if wait_after_load and wait_after_load > 0:
        try:
            await page.wait_for_timeout(wait_after_load)
        except Exception:
            pass

    try:
        await page.evaluate("""async () => {
            await new Promise(res => {
              let total = 0;
              const step = () => {
                const h = document.body.scrollHeight;
                window.scrollBy(0, Math.min(1000, h - window.scrollY));
                total += 1;
                if (window.scrollY + window.innerHeight >= document.body.scrollHeight - 2 || total > 30) {
                  res();
                } else {
                  setTimeout(step, 120);
                }
              };
              step();
            });
        }""")
    except Exception:
        pass

    # Scroll back to top after triggering lazy loading
    try:
        await page.evaluate("window.scrollTo(0, 0)")
        await page.wait_for_timeout(200)  # Small delay for rendering
    except Exception:
        pass

    html = await page.content()
    screenshot_bytes = await page.screenshot(full_page=full_page, type="png")
    title = await page.title()
    current_url = page.url

    try:
        elements_main = await page.evaluate(PAGE_SCAN_JS)
    except Exception:
        elements_main = []
    elements_frames = []

    for frame in page.frames:
        try:
            if frame == page.main_frame:
                continue
        except Exception:
            pass

        try:
            frame_res = await frame.evaluate(PAGE_SCAN_JS)
            elements_frames.append((frame, frame_res))
        except Exception:
            continue

    all_elements = []
    for e in elements_main:
        e["_frame"] = "main"
        all_elements.append(e)
    for frame, arr in elements_frames:
        prefix = f"frame[{frame.url}] "
        iframe_rect = None
        try:
            iframe_rect = await page.evaluate(
                """(frame_url) => {
                    try {
                      const iframes = Array.from(document.querySelectorAll('iframe'));
                      const f = iframes.find(i => i.src === frame_url || i.name === frame_url || (i.getAttribute && i.getAttribute('src') === frame_url));
                      if (!f) return null;
                      const r = f.getBoundingClientRect();
                      return { x: Math.round((r.left || r.x || 0) + (window.scrollX || 0)), y: Math.round((r.top || r.y || 0) + (window.scrollY || 0)), width: Math.round(r.width), height: Math.round(r.height) };
                    } catch (e) {
                      return null;
                    }
                }""",
                frame.url
            )
        except Exception:
            iframe_rect = None

        for e in arr:
            e["css_path"] = prefix + (e.get("css_path") or "")
            e["_frame"] = frame.url
            try:
                bbox = e.get("bbox")
                if bbox and isinstance(bbox, dict):
                    bx = int(bbox.get("x", 0) or 0)
                    by = int(bbox.get("y", 0) or 0)
                    if iframe_rect:
                        bx += int(iframe_rect.get("x", 0) or 0)
                        by += int(iframe_rect.get("y", 0) or 0)
                    e["bbox"] = {"x": bx, "y": by, "width": int(bbox.get("width", 0) or 0),
                                 "height": int(bbox.get("height", 0) or 0)}
            except Exception:
                pass

            all_elements.append(e)

    return {
        "html": html,
        "screenshot_bytes": screenshot_bytes,
        "title": title,
        "url": current_url,
        "elements": all_elements,
    }


def filter_and_dedupe_elements(raw_elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Robust dedupe + index assignment.
    Ensures we never pass None into string joins, and guards AD_REGEX against non-str inputs.
    """
    seen_signatures = set()
    out = []
    for e in raw_elements:
        attrs = e.get("attrs") or {}
        aid = attrs.get("id") if attrs.get("id") is not None else ""
        aname = attrs.get("name") if attrs.get("name") is not None else ""
        aid_s = str(aid) if aid is not None else ""
        aname_s = str(aname) if aname is not None else ""
        cls = (attrs.get("class") or "")
        if isinstance(cls, (list, tuple)):
            cls = " ".join([str(x) for x in cls if x is not None])
        else:
            cls = str(cls)
        txt = (e.get("text") or "") or ""
        try:
            is_ad = bool(AD_REGEX.search(cls)) or bool(AD_REGEX.search(str(txt)))
        except Exception:
            is_ad = False

        if is_ad:
            continue

        sig_parts = [
            str(e.get("tag", "") or ""),
            aid_s,
            aname_s,
            (txt[:80] if txt else ""),
            str(e.get("css_path", "") or "")
        ]
        sig = "|".join(sig_parts)

        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)

        idx = stable_index("i",
                           str(e.get("tag", "") or ""),
                           aid_s,
                           aname_s,
                           (txt or ""),
                           str(e.get("css_path", "") or ""))
        e["_index"] = idx
        out.append(e)
    return out


def sanitize_html_for_markdown(html: str) -> str:
    """
    More robust HTML cleaning:
    - Prioritize using the lxml parser; if it doesn't exist, fall back to html.parser.
    - Remove script/style/noscript/template tags.
    - Use heuristic deletion based on AD_REGEX, but first collect the nodes to be deleted before deleting them all at once (to avoid modifying the tree during traversal).
    """
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        soup = BeautifulSoup(html, "html.parser")

    for tag in soup.find_all(["script", "style", "noscript", "template", "link"]):
        try:
            tag.decompose()
        except Exception:
            pass

    to_remove = []
    try:
        all_nodes = list(soup.find_all(True))
        for node in all_nodes:
            try:
                if not isinstance(node, Tag):
                    continue
            except Exception:
                continue

            try:
                nid = node.get("id", "") or ""
            except Exception:
                nid = ""
            try:
                cls_list = node.get("class", []) or []
                if isinstance(cls_list, str):
                    cls = cls_list
                else:
                    cls = " ".join(cls_list) if cls_list else ""
            except Exception:
                cls = ""

            try:
                if AD_REGEX.search(nid) or AD_REGEX.search(cls):
                    to_remove.append(node)
            except Exception:
                continue
    except Exception:
        to_remove = []

    for node in to_remove:
        try:
            node.decompose()
        except Exception:
            pass

    return str(soup)


def dom_to_markdown(html: str, elements: List[Dict[str, Any]]) -> str:
    """
    Very lightweight DOM -> Markdown converter that inserts [i_xxx] markers near matched element text or placeholder.
    """
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        soup = BeautifulSoup(html, "html.parser")
    parts = []
    title = soup.title.string.strip() if soup.title and soup.title.string else None
    if title:
        parts.append(f"# {title}\n")
    body = soup.body or soup
    for tag in body.find_all(recursive=False):
        name = tag.name.lower() if tag.name else ""
        if name in ["h1", "h2", "h3", "h4", "h5", "h6"]:
            lvl = int(name[1])
            parts.append(f"{'#' * lvl} {tag.get_text(strip=True)}\n")
        elif name == "p":
            txt = tag.get_text(separator=" ", strip=True)
            txt = inject_indices(tag, elements, txt)
            parts.append(txt + "\n")
        elif name in ["ul", "ol"]:
            for li in tag.find_all("li", recursive=False):
                txt = li.get_text(separator=" ", strip=True)
                txt = inject_indices(li, elements, txt)
                parts.append(f"- {txt}\n")
        elif name in ["section", "main", "div", "form"]:
            texts = []
            for p in tag.find_all(["h1", "h2", "h3", "p"], recursive=False):
                t = p.get_text(separator=" ", strip=True)
                t = inject_indices(p, elements, t)
                if t:
                    texts.append(t)
            if texts:
                parts.append("\n".join(texts) + "\n")
        elif name == "table":
            rows = []
            for tr in tag.find_all("tr")[:8]:
                cols = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                rows.append("| " + " | ".join(cols) + " |")
            parts.append("\n".join(rows) + "\n")
    parts.append("\n## Controls\n")
    for e in elements:
        label = e.get("text") or e.get("attrs", {}).get("placeholder") or e.get("attrs", {}).get("aria-label") or e.get(
            "tag") or ""
        parts.append(f"- {label} [{e['_index']}]  \n  selector: `{e.get('css_path')}`\n")
    return "\n".join(parts)


def inject_indices(bs_tag, elements: List[Dict[str, Any]], default_text: str) -> str:
    """
    Try to inject indices into text by matching element text or placeholder.
    Uses best-effort heuristics.
    """
    text = default_text
    for e in elements:
        label = e.get("text") or e.get("attrs", {}).get("placeholder") or e.get("attrs", {}).get("aria-label") or ""
        if label and label in text:
            text = text.replace(label, f"{label} [{e['_index']}]")
    return text




"""
--------- Command line mode ----------                         
"""
async def capture_page_and_snapshot(
        url: str,
        wait_until: str = "networkidle",
        timeout: int = 30000,
        headless: bool = False,
        full_page: bool = True,
        wait_after_load: int = 500
) -> Dict[str, Any]:
    """
    Navigate to URL, take full page screenshot, extract HTML, title, and interactive elements using page.evaluate.
    Returns a dict with html, screenshot_bytes, title, url, elements(list)
    """
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=headless)
        context = await browser.new_context()
        page = await context.new_page()
        try:
            await page.goto(url, wait_until=wait_until, timeout=timeout)
        except Exception as e:
            try:
                await page.goto(url, wait_until="load", timeout=timeout)
            except Exception as e2:
                await browser.close()
                raise RuntimeError(f"Navigation failed: {e} / fallback failed: {e2}") from e2

        if wait_after_load and wait_after_load > 0:
            try:
                await page.wait_for_timeout(wait_after_load)
            except Exception:
                pass

        try:
            await page.evaluate("""async () => {
                await new Promise(res => {
                  let total = 0;
                  const step = () => {
                    const h = document.body.scrollHeight;
                    window.scrollBy(0, Math.min(1000, h - window.scrollY));
                    total += 1;
                    if (window.scrollY + window.innerHeight >= document.body.scrollHeight - 2 || total > 30) {
                      res();
                    } else {
                      setTimeout(step, 120);
                    }
                  };
                  step();
                });
            }""")
        except Exception:
            pass

        result = await snapshot_existing_page(
            page=page,
            full_page=full_page,
            wait_after_load=wait_after_load,
        )

        await browser.close()
        return result

def save_screenshot_to_file(screenshot_bytes: bytes, output_json_path: str) -> str:
    """
    Save the screenshot as a file and return the file path.

    The file will be saved in the same directory as the JSON file, and the filename will be generated based on the JSON filename.
    """
    if not output_json_path or output_json_path == "-":
        # If output is sent to stdout, the screenshot will be saved to the current directory.
        base_name = "snapshot"
    else:
        base_name = os.path.splitext(os.path.basename(output_json_path))[0]

    screenshot_path = f"{base_name}_screenshot.png"

    # If outputting JSON to a file, ensure the screenshot files are in the same directory.
    if output_json_path and output_json_path != "-":
        output_dir = os.path.dirname(output_json_path)
        if output_dir:
            screenshot_path = os.path.join(output_dir, screenshot_path)

    with open(screenshot_path, "wb") as f:
        f.write(screenshot_bytes)

    return screenshot_path


def assemble_output(meta: Dict[str, Any], screenshot_bytes: bytes, elements: List[Dict[str, Any]], markdown: str,
                    base64_mode: bool = True, output_json_path: str = None) -> Dict[str, Any]:
    """
    Assemble all output from the previous section.
    The screenshot storage method is determined by `base64_mode`:
    - True: Store in JSON format as base64.
    - False: Save as a file, storing only the file path in the JSON.
    """
    screenshot_info = {}

    if base64_mode:
        # base64 Mode
        screenshot_b64 = base64.b64encode(screenshot_bytes).decode("utf-8") if screenshot_bytes else None
        screenshot_info = {
            "mime": "image/png" if screenshot_b64 else None,
            "base64": screenshot_b64
        }
    else:
        # file path pattern
        if screenshot_bytes:
            screenshot_path = save_screenshot_to_file(screenshot_bytes, output_json_path)
            screenshot_info = {
                "path": screenshot_path
            }
        else:
            screenshot_info = {
                "path": None
            }

    elements_clean = []
    for e in elements:
        attrs = e.get("attrs", {})
        attrs_safe = {k: v for k, v in attrs.items() if k in SAFE_ATTRS}
        elements_clean.append({
            "index": e.get("_index"),
            "tag": e.get("tag"),
            "text": e.get("text"),
            "attributes": attrs_safe,
            "css_path": e.get("css_path"),
            "bbox": e.get("bbox"),
            "frame": e.get("_frame", "main")
        })

    return {
        "meta": meta,
        "markdown": markdown,
        "screenshot": screenshot_info,
        "elements": elements_clean
    }


# --------- CLI / main ----------
async def main_async(args):
    # 1. capture page and raw elements
    print(f"[info] Navigating to {args.url} ...")
    result = await capture_page_and_snapshot(
        url=args.url,
        wait_until=args.wait_until,
        timeout=args.timeout,
        headless=not args.headed,
        full_page=not args.viewport_only,
        wait_after_load=args.wait_after_load
    )
    markdown = result["markdown"]
    elements = result["elements"]
    screenshot_bytes = result["screenshot_bytes"]
    meta = result["meta"]
    title = meta.get("title")
    url = meta.get("url")

    print(f"[info] Page loaded: title={title!r}, url={url}")
    print(f"[info] {len(elements)} elements kept after filtering/dedupe.")

    out = assemble_output(meta, screenshot_bytes, elements, markdown, args.base64_mode, args.out)

    # write to file or stdout
    if args.out and args.out != "-":
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"[info] Snapshot written to {args.out}")
        if not args.base64_mode and screenshot_bytes:
            screenshot_path = out["screenshot"]["path"]
            print(f"[info] Screenshot saved to {screenshot_path}")
    else:
        print(json.dumps(out, ensure_ascii=False, indent=2))


def parse_args():
    p = argparse.ArgumentParser(description="Playwright snapshot: HTML + interactive elements -> JSON")
    p.add_argument("--url", required=True, help="Target URL to snapshot")
    p.add_argument("--out", default="snapshot.json",
                   help="Output JSON file (default snapshot.json). Use - to print to stdout")
    p.add_argument("--headed", action="store_true", help="Run browser headed (for debugging)")
    p.add_argument("--wait-until", dest="wait_until", default="networkidle",
                   help="Playwright waitUntil param (networkidle/load/domcontentloaded)")
    p.add_argument("--timeout", type=int, default=30000, help="Navigation timeout ms")
    p.add_argument("--wait-after-load", type=int, default=700,
                   help="Extra wait ms after initial load to allow lazy loads")
    p.add_argument("--viewport-only", action="store_true", help="Take viewport screenshot only (not full page)")
    p.add_argument("--base64-mode", type=bool, default=False,
                   help="Store screenshot as base64 in JSON (True) or as file path (False) (default: True)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        print("[info] Interrupted by user", file=sys.stderr)
    except Exception as e:
        print("[error] Exception:", repr(e), file=sys.stderr)
        raise
