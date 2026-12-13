"""Runs without the classifier weights: uv run python -m unittest discover tests"""

import sys
import types
import unittest
from unittest.mock import patch

from main import classify_record_task


class TriageTest(unittest.IsolatedAsyncioTestCase):
    async def _final_pred(self, label: str) -> str:
        async def fake_model(text):
            return {"S_AB_pred": [label]}, {"S_AB_conf": [0.9]}

        stub = types.SimpleNamespace(check_abs_model_async=fake_model)
        with patch.dict(sys.modules, {"livedb.CheckAbsModel": stub}):
            rec = await classify_record_task.fn({"title": "t", "abstract": "a"})
        return rec["final_pred"]

    async def test_rejects_only_no(self):
        self.assertEqual(await self._final_pred("no"), "no")
        self.assertEqual(await self._final_pred("maybe"), "yes")
        self.assertEqual(await self._final_pred("yes"), "yes")


if __name__ == "__main__":
    unittest.main()
