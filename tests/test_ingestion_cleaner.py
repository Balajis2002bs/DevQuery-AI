from devquery_ai.ingestion.cleaner import clean_html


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
