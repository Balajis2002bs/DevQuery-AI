from bs4 import BeautifulSoup
from markdownify import markdownify

REMOVED_TAGS = (
    "script",
    "style",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "noscript",
)


def normalize_text(text: str) -> str:
    if not any(marker in text for marker in ("Â", "â", "Ã")):
        return text

    for _ in range(2):
        try:
            text = text.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            try:
                text = text.encode("cp1252").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                break

    text = text.replace("Ã‚Â", "").replace("Â", "")
    return text.strip()


def clean_html(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")

    for tag_name in REMOVED_TAGS:
        for tag in soup.select(tag_name):
            tag.decompose()

    title = ""
    if soup.title:
        title = soup.title.get_text(" ", strip=True)

    heading = soup.find(["h1", "h2"])
    if heading:
        title = heading.get_text(" ", strip=True)

    main_content = soup.select_one("main, article, [role='main'], .document, .body")
    content_root = main_content or soup.body or soup

    for tag in content_root.select("a"):
        tag.attrs.pop("class", None)

    markdown = markdownify(str(content_root), heading_style="ATX")
    markdown = "\n".join(line.rstrip() for line in markdown.splitlines()).strip()

    return normalize_text(markdown), normalize_text(title)
