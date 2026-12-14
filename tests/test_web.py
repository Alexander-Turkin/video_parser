"""Проверки веб-обёртки без моделей и записей пользователя."""

import asyncio
import io
import json
import os
import tempfile
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from aiohttp.test_utils import AioHTTPTestCase

from tools import ollama_client, web_app


class StreamTest(TestCase):
    def ask(self, events):
        body = io.BytesIO(b"".join(json.dumps(e).encode() + b"\n" for e in events))
        with (patch.dict(os.environ, VIDEO_PARSER_STREAM="1"),
              patch.object(ollama_client._OPENER, "open", return_value=body) as request,
              patch("sys.stderr", new_callable=io.StringIO) as log):
            answer = ollama_client.ask("тест", attempts=1)
            self.assertTrue(json.loads(request.call_args.args[0].data)["stream"])
            self.assertIn("получено символов", log.getvalue())
            self.assertNotIn("Привет", log.getvalue())
            return answer

    def test_complete_stream(self):
        result = self.ask([
            {"message": {"content": "Привет"}, "done": False},
            {"message": {"content": " мир"}, "done": False},
            {"message": {"content": ""}, "done": True, "eval_count": 2, "prompt_eval_count": 3},
        ])
        self.assertEqual(result, "Привет мир")

    def test_partial_stream_is_not_a_valid_answer(self):
        with self.assertRaises(ollama_client.OllamaUnavailable):
            self.ask([{"message": {"content": "начало"}, "done": False}])
        with self.assertRaisesRegex(ollama_client.OllamaFailed, "обрезан"):
            self.ask([{"message": {"content": "начало"}, "done": True, "done_reason": "length",
                       "eval_count": 3072, "prompt_eval_count": 20}])


class ModelTest(IsolatedAsyncioTestCase):
    async def test_reuse_ollama(self):
        studio = web_app.Studio(web_app.ROOT)
        with (patch.object(web_app, "ollama_listening", return_value=True),
              patch.object(web_app.ollama_client, "preload") as preload,
              patch.object(asyncio, "create_subprocess_exec") as spawn):
            await studio.prepare()
            spawn.assert_not_called()
            preload.assert_called_once()
            self.assertFalse(studio.warming)

    async def test_missing_model(self):
        studio = web_app.Studio(web_app.ROOT)
        missing = web_app.ollama_client.OllamaUnavailable("Нет qwen3:8b")
        with (patch.object(web_app, "ollama_listening", return_value=True),
              patch.object(web_app.ollama_client, "preload", side_effect=missing)):
            await studio.prepare()
            self.assertFalse(studio.warming)
            self.assertIn("Нет qwen3:8b", studio.errors["ollama"])


class WebTest(AioHTTPTestCase):
    async def get_application(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "scripts").mkdir()
        (self.root / "data/output").mkdir(parents=True)
        self.script = self.root / "scripts/transcribe_lecture.sh"
        self.script.write_text("""
set -eu
test "$1" = "--input"
echo "================ РАСПОЗНАВАНИЕ ================"
doc="$PWD/data/output/тест 1.md"
cp "$2" "$doc"
echo "$doc"
""")
        self.enterContext(patch.object(web_app, "local_models", return_value={}))
        self.enterContext(patch.object(web_app, "ollama_listening", return_value=True))
        self.preload = self.enterContext(patch.object(web_app.ollama_client, "preload"))
        return web_app.create_app(self.root)

    async def upload(self, name="Запись 1.mp4", data=b"video", **headers):
        return await self.client.post("/upload", params={"name": name}, data=data,
                                      headers={"X-Upload": "1", **headers})

    async def finished(self):
        async with asyncio.timeout(5):
            while True:
                status = await (await self.client.get("/status")).json()
                job = status["job"]
                if not status["warming"] and job["state"] != "running":
                    return job
                await asyncio.sleep(.01)

    async def test_video(self):
        content = b"x" * 2_000_000
        self.assertEqual((await self.upload(data=io.BytesIO(content))).status, 202)
        job = await self.finished()
        self.preload.assert_called_once_with()
        self.assertEqual(job["state"], "done")
        doc = await self.client.get("/result/" + job["id"])
        self.assertEqual(await doc.read(), content)
        self.assertIn("attachment", doc.headers["Content-Disposition"])
        self.assertEqual((await self.upload()).status, 202)
        await self.finished()
        uploads = list((self.root / "data/uploads").glob("*/Запись 1.mp4"))
        self.assertCountEqual([p.stat().st_size for p in uploads], [len(content), 5])

    async def test_warning(self):
        with self.script.open("a") as script:
            script.write("exit 1\n")
        await self.upload()
        job = await self.finished()
        self.assertEqual(job["state"], "warning")
        self.assertEqual((await self.client.get("/result/" + job["id"])).status, 200)

    async def test_no_document(self):
        self.script.write_text("echo 'Нет аудиодорожки' >&2; exit 1")
        await self.upload()
        job = await self.finished()
        self.assertEqual(job["state"], "failed")
        self.assertIn("Нет аудиодорожки", job["log"])
        self.assertEqual((await self.client.get("/result/" + job["id"])).status, 404)

    async def test_busy(self):
        self.script.write_text("sleep 10")
        self.assertEqual((await self.upload()).status, 202)
        self.assertEqual((await self.upload()).status, 409)

    async def test_live_summary(self):
        self.script.write_text("""
test "$VIDEO_PARSER_STREAM" = 1 || exit 2
echo "================ САММАРИ ================"
echo "summarize.py: Ollama — часть 3 из 5" >&2
echo "Ollama: повтор запроса, попытка 2 из 2" >&2
echo "Ollama: получено символов — 123" >&2
while [ ! -f finish ]; do sleep 0.05; done
echo "summarize.py: Ollama — объединение итогов" >&2
echo "================ ИТОГОВЫЙ ДОКУМЕНТ ================"
doc="$PWD/data/output/result.md"
cp "$2" "$doc"
echo "$doc"
""")
        await self.upload()
        async with asyncio.timeout(5):
            while True:
                job = (await (await self.client.get("/status")).json())["job"]
                if job.get("generation"):
                    break
                await asyncio.sleep(.01)
        self.assertEqual(job["state"], "running")
        self.assertEqual(job["stage"], "Саммари")
        self.assertEqual(job["part"], "часть 3 из 5")
        self.assertIn("попытка 2", job["detail"])
        self.assertIn("123", job["generation"])
        self.assertIn("часть 3 из 5", job["log"])
        self.assertGreaterEqual(job["elapsed"], job["quiet"])
        (self.root / "finish").touch()
        result = await self.finished()
        self.assertEqual(result["state"], "done")
        self.assertFalse(result["part"])
        self.assertNotIn("generation", result)
        self.assertNotIn("log", result)

    async def test_reject_invalid_uploads(self):
        for name in ("../video.mp4", "file.txt", "a\nb.mp4"):
            self.assertEqual((await self.upload(name)).status, 400)
        self.assertEqual((await self.upload(data=b"")).status, 400)
        self.assertEqual((await self.upload(Origin="https://example.com")).status, 403)
        self.assertEqual((await self.client.post("/upload")).status, 403)
        self.assertEqual(list((self.root / "data/uploads").iterdir()), [])
