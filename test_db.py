import pytest

from db import (
    create_table,
    insert_experiment,
    find_experiment_by_id,
)


@pytest.fixture
def test_database(tmp_path, monkeypatch):
    # 1. 切换到 pytest 创建的临时目录
    monkeypatch.chdir(tmp_path)

    # 2. 创建一张空的实验数据表
    create_table()

    # 3. 插入一条专门用于测试的数据
    data = {
        "KF": 15.53,
        "KINJ": 12.43,
        "ACC_I": 0.90,
        "ACC_IQ": 0.89,
        "ACC_P": 0.88,
    }

    experiment_id = insert_experiment(
        data,
        "test_state.mat",
        "test_result.mat",
    )

    return experiment_id


def test_find_experiment_not_found(test_database):
    result = find_experiment_by_id(999)
    assert result is None


def test_find_experiment_found(test_database):
    result = find_experiment_by_id(test_database)

    assert result is not None
    assert result.id == test_database
    assert result.kf == 15.53