from devquery_ai.ingestion.cleaner import clean_html, normalize_text


def test_clean_html_removes_navigation_and_script() -> None:
    html = """
    <html>
      <head><title>Example Docs</title><script>alert('x')</script></head>
      <body>
        <nav>Navigation</nav>
        <main>
          <h1>Install</h1>
          <p>Run the package installer.</p>
        </main>
      </body>
    </html>
    """

    markdown, section_title = clean_html(html)

    assert section_title == "Install"
    assert "Navigation" not in markdown
    assert "alert" not in markdown
    assert "Run the package installer" in markdown


def test_normalize_text_removes_mojibake() -> None:
    mojibake_text = "Ã‚Â Hello, world! Ã‚Â"
    expected_output = "Hello, world!"

    assert normalize_text(mojibake_text) == expected_output


def test_normalize_text_recovers_utf8_characters() -> None:
    assert normalize_text("The Python standard library[Â¶]") == "The Python standard library[¶]"

    
