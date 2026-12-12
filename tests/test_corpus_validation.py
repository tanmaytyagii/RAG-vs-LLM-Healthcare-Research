from scripts.fetch_corpus import licence_is_acceptable, parse_articles


def test_corpus_requires_exact_licence_host_and_terms():
    assert licence_is_acceptable("https://creativecommons.org/licenses/by/4.0/")
    assert licence_is_acceptable("https://creativecommons.org/publicdomain/zero/1.0/")
    assert not licence_is_acceptable("https://creativecommons.org/licenses/by-nc/4.0/")
    assert not licence_is_acceptable("https://creativecommons.org/licenses/by-nd/4.0/")
    assert not licence_is_acceptable("https://unrelated.test/creativecommons.org/licenses/by/4.0/")


def test_single_jats_article_root_is_ingested():
    xml = b"""<article xmlns:xlink="http://www.w3.org/1999/xlink">
        <front><article-meta><article-id pub-id-type="pmc">123</article-id>
        <title-group><article-title>Public fixture</article-title></title-group>
        <permissions><license><license-p><uri xlink:href="https://creativecommons.org/licenses/by/4.0/"/>
        </license-p></license></permissions></article-meta></front>
        <body><p>Example text.</p></body></article>"""
    (article,) = parse_articles(xml)
    assert article["pmcid"] == "PMC123"
    assert article["acceptable"] is True
    assert article["text"] == "Example text."


def test_manifest_detects_changed_and_untracked_text(tmp_path):
    from scripts.fetch_corpus import verify_corpus, write_corpus

    entries = [
        {
            "pmcid": "PMC123",
            "title": "Fixture",
            "licence": "https://creativecommons.org/licenses/by/4.0/",
            "acceptable": True,
            "text": "Fixture paragraph. " * 40,
        },
        {"pmcid": "../unsafe", "acceptable": True},
    ]
    manifest = write_corpus(entries, tmp_path)
    assert manifest["n_documents"] == 1
    assert manifest["n_skipped"] == 1
    assert verify_corpus(tmp_path) == 0
    (tmp_path / "PMC123.txt").write_text("Changed fixture")
    assert verify_corpus(tmp_path) == 1
    (tmp_path / "PMC123.txt").unlink()
    (tmp_path / "extra.txt").write_text("Untracked fixture")
    assert verify_corpus(tmp_path) == 1


def test_embedded_body_licence_does_not_authorize_entire_document():
    (article,) = parse_articles(b"""<article xmlns:xlink="http://www.w3.org/1999/xlink">
        <front><article-meta><article-id pub-id-type="pmcid">PMC123</article-id></article-meta></front>
        <body><fig><permissions><license><uri xlink:href="https://creativecommons.org/licenses/by/4.0/"/>
        </license></permissions></fig></body></article>""")
    assert article["acceptable"] is False
