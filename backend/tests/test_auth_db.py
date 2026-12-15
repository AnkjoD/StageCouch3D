"""Tests for SQLite persistence and student authentication."""

from pathlib import Path

import pytest

from app.services.db import StageCoachDB


@pytest.fixture()
def db(tmp_path: Path) -> StageCoachDB:
    return StageCoachDB(tmp_path / "test.db")


def test_demo_student_seeded_and_login_works(db: StageCoachDB):
    res = db.login_user("student1", "123456")
    assert res["token"]
    assert res["user"]["username"] == "student1"
    assert db.get_user_by_token(res["token"])["username"] == "student1"


def test_wrong_password_rejected(db: StageCoachDB):
    with pytest.raises(ValueError):
        db.login_user("student1", "sai-mat-khau")


def test_register_duplicate_and_validation(db: StageCoachDB):
    created = db.register_user("an_mssv", "abcd", "Nguyen Van An")
    assert created["user"]["display_name"] == "Nguyen Van An"
    with pytest.raises(ValueError):
        db.register_user("an_mssv", "abcd")
    with pytest.raises(ValueError):
        db.register_user("ab", "abcd")
    with pytest.raises(ValueError):
        db.register_user("valid_name", "123")
    assert db.login_user("an_mssv", "abcd")["user"]["username"] == "an_mssv"


def test_history_is_per_user_and_persists(tmp_path: Path):
    path = tmp_path / "persist.db"
    db1 = StageCoachDB(path)
    uid_a = db1.register_user("user_a", "pass1234")["user"]["id"]
    uid_b = db1.register_user("user_b", "pass1234")["user"]["id"]

    report = {"mode": "defense_hall", "overall_score": 81.5, "delivery_score": 78.0,
              "content_score": 84.0, "quadrant": "MASTER"}
    db1.save_session_report("sess_a1", uid_a, 5, report)
    db1.save_qa_answer("sess_a1", uid_a, "q_1", "Câu trả lời", 77.0, "Tốt")

    # Re-open the DB file: data must survive (not RAM-only)
    db2 = StageCoachDB(path)
    hist_a = db2.list_history(uid_a)
    assert [h["id"] for h in hist_a] == ["sess_a1"]
    assert hist_a[0]["overall_score"] == 81.5
    assert db2.list_history(uid_b) == []
    assert db2.get_saved_report("sess_a1")["quadrant"] == "MASTER"
