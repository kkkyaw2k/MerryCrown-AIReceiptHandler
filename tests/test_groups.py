"""Offline check of user-defined grouping: no model calls, no Supabase writes.
Run from the repo root: python tests/test_groups.py (or pytest tests)."""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # stage_config.json is read relative to cwd

import receiptpipeline as rp
from model import UploadRequest


class FakeTable:
    def __init__(self, rows):
        self.rows = rows

    def insert(self, row):
        self.rows.append(row)
        return self

    def execute(self):
        return None


class FakeSupabase:
    def __init__(self):
        self.rows = []

    def table(self, name):
        assert name == "draft_receipt"
        return FakeTable(self.rows)


def run(request, stage1_result=None):
    calls = {"stage1": 0}

    async def fake_stage1(client, urls):
        calls["stage1"] += 1
        return stage1_result

    async def fake_stage2(client, urls):
        return "### Store Name\nX"

    async def fake_stage3(client, md):
        return {"store_name": "X", "total": 1.0}

    rp.group_images_stage1, rp.transcribe_stage2, rp.parse_stage3 = fake_stage1, fake_stage2, fake_stage3
    rp.openaiclient = lambda: None
    sb = FakeSupabase()
    asyncio.run(rp.process_receipts_background(request, sb))
    return calls["stage1"], sb.rows


def test_user_groups_skip_stage1():
    req = UploadRequest(customer_id=1, img_urls=["a", "b", "c"], groups=[["a", "b"], ["c"], []])
    stage1_calls, rows = run(req)
    assert stage1_calls == 0
    assert sorted(r["img_url"] for r in rows) == [["a", "b"], ["c"]]


def test_auto_mode_unchanged():
    req = UploadRequest(customer_id=1, img_urls=["a", "b"])  # old payload, no groups
    stage1_calls, rows = run(req, stage1_result=[["a", "b"]])
    assert stage1_calls == 1
    assert [r["img_url"] for r in rows] == [["a", "b"]]


if __name__ == "__main__":
    test_user_groups_skip_stage1()
    test_auto_mode_unchanged()
    print("ok")
