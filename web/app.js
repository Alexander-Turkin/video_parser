const $ = selector => document.querySelector(selector);
const choose = $("#choose");
const drop = $("#drop");
const file = $("#file");
let uploading = false;
let dismissed;
let error = "";

function duration(seconds) {
  const minutes = Math.floor(seconds / 60);
  return minutes + " мин " + String(seconds % 60).padStart(2, "0") + " с";
}

function render(job) {
  const visible = job && job.id !== dismissed;
  drop.hidden = !!visible;
  $("#job").hidden = !visible;
  if (!visible) return;
  $("#job").dataset.id = job.id;

  const busy = ["uploading", "running"].includes(job.state);
  const title = {
    uploading: "Сохраняем запись",
    running: [job.stage, job.part].filter(Boolean).join(" · "),
    failed: "Не удалось обработать запись",
    warning: "Готово с пометками",
    done: "Расшифровка готова"
  };
  $("#symbol").classList.toggle("busy", busy);
  $("#symbol").textContent = busy ? "" : job.state === "done" ? "✓" : "!";
  if ($("#stage").textContent !== title[job.state]) $("#stage").textContent = title[job.state];
  $("#filename").textContent = job.name;
  $("#progress").hidden = !uploading;
  const running = job.state === "running";
  const detail = [job.detail, job.generation].filter(Boolean).join(" · ");
  $("#detail").hidden = !running || !detail;
  $("#detail").textContent = detail;
  $("#timing").hidden = !running || job.elapsed == null;
  if (!$("#timing").hidden) {
    $("#timing").textContent = "Прошло " + duration(job.elapsed) +
      " · Последняя запись в журнале " + duration(job.quiet) + " назад";
  }
  $("#message").textContent = job.result ? "Документ сохранён в data/output/" + job.result :
    running && job.stage === "Саммари" ? "Речь распознана. Ollama готовит саммари по частям. Один запрос может занимать несколько минут." :
    running ? "Обработка продолжится, даже если закрыть вкладку." :
    job.state === "failed" ? "Исходный файл сохранён. Подробности в журнале." : "";
  $("details").hidden = !job.log;
  const log = $("pre");
  if (job.log && log.textContent !== job.log) {
    const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 5;
    log.textContent = job.log;
    if (atEnd) log.scrollTop = log.scrollHeight;
  }
  $("#download").hidden = !job.result;
  if (job.result) $("#download").href = "/result/" + job.id;
  $("#reset").hidden = busy;
}

let poll;
async function refresh() {
  poll?.abort();
  const current = poll = new AbortController();
  const timeout = setTimeout(() => current.abort(), 8000);
  try {
    const response = await fetch("/status", {signal: current.signal});
    if (!response.ok) throw new Error();
    const {job, errors, warming} = await response.json();
    for (const id of ["gigaam", "pyannote", "ollama"]) {
      const model = $("#" + id);
      const pending = id === "ollama" && warming;
      model.className = errors[id] ? "warn" : pending ? "" : "ready";
      model.title = errors[id] || (pending ? "Загрузка модели" : "Модель доступна");
    }
    $("#ollama small").textContent = warming ? "Загрузка модели…" : "Пунктуация и саммари";
    $("#warnings").textContent = Object.values(errors).join("\n");
    choose.disabled = !!errors.gigaam;
    $("#error").textContent = error;
    if (!uploading) render(job);
  } catch {
    if (current !== poll) return;
    choose.disabled = true;
    if (!uploading && !$("#job").hidden && $("#symbol").classList.contains("busy")) {
      $("#symbol").classList.remove("busy");
      $("#symbol").textContent = "!";
      $("#stage").textContent = "Не удалось обновить статус";
      $("#message").textContent = "Пробуем восстановить связь…";
      $("#timing").hidden = $("#detail").hidden = true;
    }
    $("#error").textContent = "Нет связи с сервером. Проверьте, запущена ли команда bash scripts/web.sh.";
  } finally {
    clearTimeout(timeout);
    if (current === poll) setTimeout(() => { if (current === poll) refresh(); }, 2000);
  }
}

function upload(files) {
  if (uploading || choose.disabled || drop.hidden || !files.length) return;
  if (files.length > 1 || !files[0].size) {
    error = files.length > 1 ? "Выберите один файл." : "Файл пуст. Выберите другую запись.";
    $("#error").textContent = error;
    return;
  }
  const input = files[0];
  const request = new XMLHttpRequest();
  request.open("POST", "/upload?name=" + encodeURIComponent(input.name));
  request.setRequestHeader("X-Upload", "1");
  uploading = true;
  error = "";
  $("#error").textContent = "";
  $("#progress").value = 0;
  render({state: "uploading", name: input.name, id: "local"});
  request.upload.onprogress = event => {
    if (event.lengthComputable) $("#progress").value = 100 * event.loaded / event.total;
  };
  request.onloadend = () => {
    uploading = false;
    if (request.status === 202) {
      render(JSON.parse(request.responseText));
    } else {
      error = request.responseText || "Загрузка прервалась. Попробуйте ещё раз.";
      $("#error").textContent = error;
      render(null);
    }
    refresh();
  };
  request.send(input);
}

choose.onclick = () => file.click();
file.onchange = () => {
  upload(file.files);
  file.value = "";
};
$("#reset").onclick = () => {
  dismissed = $("#job").dataset.id;
  render(null);
  choose.focus();
};
document.addEventListener("dragover", event => event.preventDefault());
document.addEventListener("drop", event => event.preventDefault());
drop.ondragover = () => drop.classList.add("over");
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = event => {
  drop.classList.remove("over");
  upload(event.dataTransfer.files);
};

refresh();
