"""Validate a built documentation site using only the Python standard library."""

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1] / "docs" / "build"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.urls = []
        self.translations = []
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if "data-language" in attrs:
            self.translations.append(attrs["href"])
        for key in ("href", "src", "data-home", "data-main"):
            if attrs.get(key):
                self.urls.append(attrs[key])


def local_path(page, url):
    path = (page.parent / unquote(url.path)).resolve() if url.path else page
    if path.is_dir():
        path = path / "index.html"
    if ROOT not in path.parents or not path.is_file():
        raise ValueError(f"Broken local URL in {page}: {url.geturl()}")
    return path


def check():
    pages = {}
    for path in ROOT.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Symlink in site: {path}")
        if path.is_dir():
            continue
        if path.suffix not in {".html", ".css", ".js", ".inv"} and path.name not in {
            ".nojekyll", ".documenter-siteinfo.json"
        }:
            raise ValueError(f"Unexpected publication file: {path}")
        if path.suffix == ".html":
            pages[path] = Page(path)

    for home in ("index.html", "en/index.html", "zh/index.html"):
        if ROOT / home not in pages:
            raise ValueError(f"Missing {home}")

    for path, page in pages.items():
        for link in page.urls:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = local_path(path, url)
            if url.fragment and target in pages and unquote(url.fragment) not in pages[target].ids:
                raise ValueError(f"Missing anchor in {path}: {link}")
        if path == ROOT / "index.html":
            continue
        lang, *parts = path.relative_to(ROOT).parts
        other = "zh" if lang == "en" else "en"
        expected = ROOT.joinpath(other, *parts)
        if len(page.translations) != 1 or local_path(path, urlsplit(page.translations[0])) != expected:
            raise ValueError(f"Language link mismatch in {path}")
        if page.ids != pages[expected].ids:
            raise ValueError(f"Language versions have different anchors: {path}")

    print(f"Validated {len(pages)} pages including local links and language switches.")


if __name__ == "__main__":
    check()
