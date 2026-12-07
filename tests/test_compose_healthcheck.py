import pytest

from somop.compose import build_load_compose, build_run_compose


def _db_healthcheck(compose):
    return compose["services"]["db"]["healthcheck"]["test"][-1]


@pytest.mark.parametrize(
    "compose",
    [
        build_load_compose(db_name="mydb", db_password="postgres", data_dir="."),
        build_run_compose(
            db_name="mydb",
            db_password="postgres",
            data_dir=".",
            collection_id="c",
            api_url="http://api",
            api_username="u",
            api_password="p",
        ),
    ],
    ids=["load", "run"],
)
def test_db_is_only_healthy_once_it_accepts_tcp_connections_to_the_target_db(compose):
    check = _db_healthcheck(compose)

    assert "-h 127.0.0.1" in check
    assert "-d mydb" in check
