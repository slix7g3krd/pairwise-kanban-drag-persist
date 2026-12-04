# pairwise-kanban-drag-persist

## 领域

应用开发

## 主题

看板拖拽排序与持久化

## 说明

放下按快照校验、顺序按持久化、移动按幂等键。

## 目录

- `web/__init__.py`
- `web/kanbandrag.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_kanbandrag.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
