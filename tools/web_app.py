"""Локальный интерфейс scripts/transcribe_lecture.sh."""

import argparse
import asyncio
import importlib.util
import os
import re
import signal
import socket
import time
import webbrowser
from collections import deque
from contextlib import suppress
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

from aiohttp import web

from . import diarize, ollama_client, transcribe

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "web"
EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".wav",
              ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}


def local_models():
    errors = {}
    if importlib.util.find_spec("gigaam") is None:
        errors["gigaam"] = "В окружении проекта нет пакета gigaam."
    else:
        try:
            weights = Path(transcribe.DEFAULT_DOWNLOAD_ROOT).expanduser()
            transcribe.check_weights(transcribe.DEFAULT_MODEL, weights)
        except transcribe.ToolError as exc:
            errors["gigaam"] = str(exc)
    try:
        diarize.check_package()
        diarize.check_cache(diarize.default_cache_dir(), diarize.DEFAULT_MODEL)
    except diarize.ToolError as exc:
        errors["pyannote"] = f"{str(exc).splitlines()[0]}. В документе может не быть имён говорящих."
    return errors


def ollama_listening():
    try:
        with socket.create_connection(("127.0.0.1", 11434), timeout=1):
            return True
    except OSError:
        return False


def update_progress(job, line):
    """Показываем счётчики внутри длинного этапа, без оценки времени до конца."""
    if line.startswith("Ollama: получено символов"):
        job["generation"] = line
        return
    job.pop("generation", None)
    if line.startswith("================ "):
        job.update(stage=line.strip("= ").capitalize(), detail="", part="")
    elif match := re.match(r"чанк \d+ \((\d+)/(\d+)\)", line):
        job["detail"] = f"Распознано фрагментов {match[1]} из {match[2]}"
    elif line.startswith("шаг: "):
        job["part"] = line.removeprefix("шаг: ").capitalize()
        job["detail"] = ""
    elif re.match(r"\d+% \(\d+ из \d+\)", line):
        job["detail"] = line
    elif match := re.fullmatch(r"(?:summarize|punctuate)\.py: Ollama — (часть \d+ из \d+)", line):
        job.update(part=match[1], detail="")
    elif line.startswith("summarize.py: Ollama — объединение итогов"):
        job.update(part="", detail="Объединяем итоги всех частей")
    elif line.startswith("summarize.py: Ollama — "):
        job["detail"] = line.split(" — ", 1)[1]
    elif line.startswith("Ollama: повтор"):
        job["detail"] = line


async def stop_process(process):
    # У bash есть дочерние процессы (tee, ffmpeg, Python с моделями).
    if process and process.returncode is None:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), 5)
            except TimeoutError:
                os.killpg(process.pid, signal.SIGKILL)
                await process.wait()


class Studio:
    def __init__(self, root):
        self.root = root
        self.errors = local_models()
        self.warming = True
        self.ollama = None
        self.running = None
        self.job = None
        self.results = {}

    async def prepare(self):
        try:
            if "OLLAMA_TEST_BIN" not in os.environ and not ollama_listening():
                logs = self.root / "data"
                logs.mkdir(exist_ok=True)
                with (logs / "ollama.log").open("a") as log:
                    self.ollama = await asyncio.create_subprocess_exec(
                        "ollama", "serve", start_new_session=True,
                        env={**os.environ, "OLLAMA_HOST": "127.0.0.1:11434"},
                        stdout=log, stderr=log,
                    )
                for _ in range(60):
                    await asyncio.sleep(0.25)
                    if ollama_listening() or self.ollama.returncode is not None:
                        break
            await asyncio.to_thread(ollama_client.preload)
        except (OSError, ollama_client.OllamaError) as exc:
            self.errors["ollama"] = f"{exc}. Текст может остаться без пунктуации и саммари."
        finally:
            self.warming = False

    async def lifecycle(self, app):
        warmup = asyncio.create_task(self.prepare())
        try:
            yield
        finally:
            for task in (self.running, warmup):
                if task:
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
            await stop_process(self.ollama)

    async def status(self, request):
        job = self.job
        if job and job["state"] == "running":
            now = time.monotonic()
            job = dict(job, elapsed=int(now - self.started), quiet=int(now - self.last_output))
        return web.json_response({"job": job, "errors": self.errors, "warming": self.warming},
                                 headers={"Cache-Control": "no-store"})

    async def upload(self, request):
        if request.headers.get("X-Upload") != "1":
            raise web.HTTPForbidden()
        if self.job and self.job["state"] in ("uploading", "running"):
            raise web.HTTPConflict(text="Дождитесь окончания обработки текущей записи.")
        if "gigaam" in self.errors:
            raise web.HTTPServiceUnavailable(text=self.errors["gigaam"])
        name = request.query.get("name", "")
        if (not name or name.startswith(".") or re.search(r'[/\\\x00-\x1f\x7f]', name)
                or len(name.encode()) > 220 or Path(name).suffix.lower() not in EXTENSIONS):
            raise web.HTTPBadRequest(text="Проверьте имя и формат файла. Выберите видео или аудио.")
        job_id = uuid4().hex
        folder = self.root / "data/uploads" / job_id
        source = folder / name
        previous = self.job
        folder.mkdir(parents=True)
        self.job = {"id": job_id, "name": name, "state": "uploading"}
        try:
            with source.open("xb") as file:
                async for chunk in request.content.iter_chunked(1024 * 1024):
                    file.write(chunk)
                if not file.tell():
                    raise web.HTTPBadRequest(text="Файл пуст. Выберите другую запись.")
            self.started = self.last_output = time.monotonic()
            self.job.update(state="running", stage="Подготовка записи")
        except OSError as exc:
            raise web.HTTPInternalServerError(text=f"Не удалось сохранить файл. {exc}") from exc
        finally:
            if self.job["state"] == "uploading":
                self.job = previous
                source.unlink(missing_ok=True)
                folder.rmdir()
        self.running = asyncio.create_task(self.transcribe(source))
        return web.json_response(self.job, status=202)

    async def transcribe(self, source):
        job = self.job
        tail = deque(maxlen=30)
        process = None
        try:
            process = await asyncio.create_subprocess_exec(
                "bash", "scripts/transcribe_lecture.sh", "--input", str(source),
                cwd=self.root, stdin=asyncio.subprocess.DEVNULL,
                env={**os.environ, "PYTHONUNBUFFERED": "1", "VIDEO_PARSER_STREAM": "1"},
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
            async for raw in process.stdout:
                line = raw.decode(errors="replace").strip()
                if not line:
                    continue
                self.last_output = time.monotonic()
                tail.append(line)
                job["log"] = "\n".join(tail)[-6000:]
                update_progress(job, line)
            code = await process.wait()
            # Последняя строка скрипта — абсолютный путь к итоговому Markdown.
            result = Path(tail[-1]) if tail else None
            if (code in (0, 1) and result and result.parent == self.root / "data/output"
                    and result.suffix == ".md" and result.is_file() and not result.is_symlink()):
                self.results[job["id"]] = result
                job.update(state="warning" if code else "done", result=result.name)
            else:
                job.update(state="failed")
            if job["state"] == "done":
                job.pop("log", None)
            elif not tail:
                job["log"] = f"Скрипт завершился с кодом {code} без вывода."
        except (OSError, ValueError) as exc:
            job.update(state="failed", log=str(exc))
        finally:
            await stop_process(process)

    async def download(self, request):
        path = self.results.get(request.match_info["id"])
        if not path or not path.is_file() or path.is_symlink():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={
            "Content-Disposition": "attachment; filename*=UTF-8''" + quote(path.name),
            "Cache-Control": "no-store",
        })


@web.middleware
async def local_only(request, handler):
    if not re.fullmatch(r"(127\.0\.0\.1|localhost)(:\d+)?", request.host):
        raise web.HTTPForbidden()
    if request.headers.get("Origin", "http://" + request.host) != "http://" + request.host:
        raise web.HTTPForbidden()
    return await handler(request)


def create_app(root=ROOT):
    studio = Studio(root)
    app = web.Application(middlewares=[local_only])
    app.cleanup_ctx.append(studio.lifecycle)

    async def page(request):
        return web.FileResponse(ASSETS / (request.path[1:] or "index.html"),
                                headers={"X-Frame-Options": "DENY"})

    for path in ("/", "/app.js", "/style.css"):
        app.router.add_get(path, page)
    app.router.add_get("/status", studio.status)
    app.router.add_post("/upload", studio.upload)
    app.router.add_get("/result/{id}", studio.download)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Не открывать браузер")
    args = parser.parse_args()

    def ready(message):
        url = f"http://127.0.0.1:{args.port}/"
        print(f"Расшифровка записей — {url}  (Ctrl+C для остановки)", flush=True)
        if not args.no_browser:
            webbrowser.open(url)

    web.run_app(create_app(), host="127.0.0.1", port=args.port, print=ready)
