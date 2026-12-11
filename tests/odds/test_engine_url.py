from src.utils.db import _engine_url


def test_bare_postgres_url_uses_psycopg2():
    assert (
        _engine_url("postgresql://db.example.co:5432/postgres")
        == "postgresql+psycopg2://db.example.co:5432/postgres"
    )
    assert (
        _engine_url("postgres://db.example.co:5432/postgres")
        == "postgresql+psycopg2://db.example.co:5432/postgres"
    )


def test_explicit_driver_is_left_alone():
    psycopg2_url = "postgresql+psycopg2://db.example.co/postgres"
    psycopg3_url = "postgresql+psycopg://db.example.co/postgres"
    assert _engine_url(psycopg2_url) == psycopg2_url
    assert _engine_url(psycopg3_url) == psycopg3_url
