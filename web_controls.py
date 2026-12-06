"""Clanki Stream vision controls and System resource monitor."""

LIVE_FRAME_SCRIPT = """<script>
(() => {
    const images = Array.from(document.querySelectorAll("img[data-live-src]"));
    if (!images.length) return;
    const frameInterval = 1000 / 7;
    const retryInterval = 500;
    const requestTimeout = 2500;
    let active = true;

    function visible() {
        return active && !document.hidden;
    }

    function watch(image) {
        let timer = null;
        let pending = null;
        let displayed = null;

        function schedule(delay = 0) {
            if (visible() && pending === null && timer === null) {
                timer = setTimeout(refresh, delay);
            }
        }

        async function refresh() {
            timer = null;
            if (!visible()) return;
            const started = performance.now();
            const controller = new AbortController();
            const {signal} = controller;
            const timeout = setTimeout(() => controller.abort(), requestTimeout);
            let decoder = null;
            let next = null;
            let success = false;
            pending = controller;
            signal.addEventListener("abort", () => decoder?.removeAttribute("src"), {once: true});

            try {
                const response = await fetch(image.dataset.liveSrc, {cache: "no-store", signal});
                if (!response.ok) return;
                const blob = await response.blob();
                if (!blob.size || signal.aborted || !visible()) return;
                next = URL.createObjectURL(blob);
                decoder = new Image();
                decoder.src = next;
                await decoder.decode();
                if (signal.aborted || !visible()) return;

                image.src = next;
                if (displayed !== null) URL.revokeObjectURL(displayed);
                displayed = next;
                next = null;
                success = true;
            } catch {
                // Keep the last complete frame during a dropped request or invalid JPEG.
            } finally {
                clearTimeout(timeout);
                if (next !== null) URL.revokeObjectURL(next);
                pending = null;
                const remaining = frameInterval - (performance.now() - started);
                schedule(Math.max(success || signal.aborted ? 0 : retryInterval, remaining));
            }
        }

        function pause(leave = false) {
            clearTimeout(timer);
            timer = null;
            pending?.abort();
            if (leave && displayed !== null) {
                image.removeAttribute("src");
                URL.revokeObjectURL(displayed);
                displayed = null;
            }
        }

        return {schedule, pause};
    }

    const streams = images.map(watch);

    function updateVisibility() {
        for (const stream of streams) {
            if (visible()) stream.schedule();
            else stream.pause();
        }
    }

    document.addEventListener("visibilitychange", updateVisibility);
    window.addEventListener("pagehide", () => {
        active = false;
        for (const stream of streams) stream.pause(true);
    });
    window.addEventListener("pageshow", () => {
        active = true;
        updateVisibility();
    });
    updateVisibility();
})();
</script>"""


VISION_CONTROLS = """\
<style>
.vision-controls{display:flex;flex:none;align-items:center;flex-wrap:wrap;gap:.2rem .55rem;
  font-size:.8rem;margin-top:.35rem}
.vision-controls [role=group]{display:inline-flex;flex:0 0 auto;width:auto;margin:0}
.vision-controls button{font-size:.8rem;min-height:1.75rem;padding:.1rem .45rem}
.vision-controls [role=status]{color:var(--pico-muted-color)}
</style>
<div class="vision-controls" id="vision-controls">
  <strong id="vision-label">Bildanalyse</strong>
  <div role="group" aria-labelledby="vision-label">
    <button type="button" class="outline" aria-pressed="false" data-vision-mode="auto">Auto</button>
    <button type="button" class="outline" aria-pressed="false" data-vision-mode="on">Ein</button>
    <button type="button" class="outline" aria-pressed="false" data-vision-mode="off">Aus</button>
  </div>
  <small role="status">Lädt …</small>
</div>
<script>
(() => {
    const panel = document.getElementById("vision-controls");
    const buttons = Array.from(panel.querySelectorAll("[data-vision-mode]"));
    const status = panel.querySelector("[role=status]");
    let changing = false;
    let revision = 0;

    function display(mode, text) {
        for (const button of buttons) {
            const selected = button.dataset.visionMode === mode;
            button.setAttribute("aria-pressed", String(selected));
            button.classList.toggle("outline", !selected);
        }
        if (status.textContent !== text) status.textContent = text;
    }

    async function request(options) {
        const response = await fetch("/vision", {
            cache: "no-store",
            signal: AbortSignal.timeout(2500),
            ...options,
        });
        if (!response.ok) {
            const payload = await response.json().catch(() => ({}));
            throw new Error(payload.error || "Bildanalyse nicht erreichbar");
        }
        return response;
    }

    async function readMode() {
        const {mode, front_active, table_active} = await (await request()).json();
        if (!buttons.some(button => button.dataset.visionMode === mode)
            || typeof front_active !== "boolean" || typeof table_active !== "boolean") {
            throw new Error("Bildanalyse-Status fehlt");
        }
        return [mode, "Vorn " + (front_active ? "aktiv" : "pausiert")
            + " · Tisch " + (table_active ? "aktiv" : "pausiert")];
    }

    async function refresh() {
        const current = revision;
        try {
            if (changing || document.hidden) return;
            const state = await readMode();
            if (current === revision) display(...state);
        } catch {
            if (current === revision) display(null, "Status nicht verfügbar");
        } finally {
            setTimeout(refresh, 2000);
        }
    }

    for (const button of buttons) {
        button.addEventListener("click", async () => {
            changing = true;
            revision += 1;
            for (const control of buttons) control.disabled = true;
            status.textContent = "Übernimmt …";
            try {
                await request({
                    method: "POST",
                    headers: {"Content-Type": "text/plain; charset=utf-8"},
                    body: button.dataset.visionMode,
                });
                display(...await readMode());
            } catch (error) {
                status.textContent = error.message || "Änderung nicht bestätigt";
            } finally {
                changing = false;
                for (const control of buttons) control.disabled = false;
            }
        });
    }

    refresh();
})();
</script>"""


SYSTEM_BODY = """\
<style>
.system-status-line{display:flex;flex-wrap:wrap;gap:.2rem .65rem;color:var(--pico-muted-color)}
.system-metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,13rem),1fr));gap:.75rem}
.system-metrics article{margin:0 0 1rem}
.system-metrics h2{font-size:1rem;margin-bottom:.3rem}
.system-metrics progress{margin:.5rem 0 0}
.system-metrics progress[hidden]{display:none}
.system-processes table{table-layout:fixed;font-size:.85rem}
.system-processes :is(th,td){padding:.35rem .3rem}
.system-processes th[scope=row]{overflow-wrap:anywhere}
.system-processes :is(th,td):not(:first-child){text-align:right;font-variant-numeric:tabular-nums}
.system-processes thead th:first-child{width:42%}
.system-processes thead th:nth-child(2){width:14%}
.system-processes thead th:nth-child(3){width:19%}
.system-processes thead th:nth-child(4){width:25%}
</style>
<section aria-labelledby="system-heading">
  <h1 id="system-heading">System</h1>
  <p class="system-status-line"><span id="system-status" role="status">Lädt …</span>
    <span id="system-sample-time"></span></p>
  <div class="system-metrics">
    <article>
      <h2>CPU</h2>
      <strong id="system-cpu">—</strong>
      <progress id="system-cpu-bar" max="100" aria-label="CPU-Auslastung" hidden></progress>
    </article>
    <article>
      <h2>Arbeitsspeicher</h2>
      <strong id="system-memory">—</strong>
      <progress id="system-memory-bar" max="100" aria-label="Auslastung des Arbeitsspeichers" hidden></progress>
    </article>
  </div>
  <section class="system-processes" aria-labelledby="system-process-heading">
    <h2 id="system-process-heading">Prozesse</h2>
    <table aria-labelledby="system-process-heading">
      <thead><tr><th scope="col">Prozess</th><th scope="col">PID</th>
        <th scope="col">CPU</th><th scope="col">RAM</th></tr></thead>
      <tbody id="system-process-list"><tr><td colspan="4">Lädt …</td></tr></tbody>
    </table>
  </section>
</section>
<script>
(() => {
    const cpu = document.getElementById("system-cpu");
    const cpuBar = document.getElementById("system-cpu-bar");
    const memory = document.getElementById("system-memory");
    const memoryBar = document.getElementById("system-memory-bar");
    const status = document.getElementById("system-status");
    const sampleTime = document.getElementById("system-sample-time");
    const processes = document.getElementById("system-process-list");
    const number = new Intl.NumberFormat("de-DE", {maximumFractionDigits: 1});
    const time = new Intl.DateTimeFormat("de-DE", {timeStyle: "medium"});

    function format(value, unit) {
        return Number.isFinite(value) ? number.format(value) + unit : "—";
    }

    function updateProgress(progress, value) {
        progress.hidden = !Number.isFinite(value);
        if (!progress.hidden) progress.value = value;
    }

    function showStatus(text) {
        if (status.textContent !== text) status.textContent = text;
    }

    function emptyTable(message) {
        processes.replaceChildren();
        const cell = processes.insertRow().insertCell();
        cell.colSpan = 4;
        cell.textContent = message;
    }

    function render(data) {
        if (!data || !data.memory || !Array.isArray(data.processes)) throw new Error("Messwerte fehlen");
        cpu.textContent = format(data.cpu_percent, " %");
        updateProgress(cpuBar, data.cpu_percent);
        const ram = data.memory;
        memory.textContent = Number.isFinite(ram.used_mib) && Number.isFinite(ram.total_mib)
            ? number.format(ram.used_mib) + " / " + format(ram.total_mib, " MiB") : "—";
        updateProgress(memoryBar, ram.percent);

        const rows = document.createDocumentFragment();
        for (const item of data.processes) {
            if (!item || !Number.isInteger(item.pid)) continue;
            const row = document.createElement("tr");
            const name = document.createElement("th");
            name.scope = "row";
            name.textContent = item.name || "—";
            row.append(name);
            for (const text of [String(item.pid), format(item.cpu_percent, " %"), format(item.rss_mib, " MiB")]) {
                row.insertCell().textContent = text;
            }
            rows.append(row);
        }
        if (rows.childElementCount) processes.replaceChildren(rows);
        else emptyTable("Keine Prozesse verfügbar");
        sampleTime.textContent = "Stand " + time.format(new Date());
        showStatus("Live");
    }

    async function refresh() {
        try {
            if (document.hidden) return;
            const response = await fetch("/system/status", {cache: "no-store", signal: AbortSignal.timeout(2500)});
            if (!response.ok) throw new Error("Systemstatus nicht erreichbar");
            render(await response.json());
        } catch {
            showStatus("Messwerte nicht erreichbar");
            if (!sampleTime.textContent) emptyTable("Keine aktuellen Daten verfügbar");
        } finally {
            setTimeout(refresh, 2000);
        }
    }

    refresh();
})();
</script>"""


VOLUME_CONTROL = """\
<div id="clanki-volume" class="clanki-volume">
  <label for="clanki-volume-slider">Lautstärke</label>
  <input id="clanki-volume-slider" type="range" min="0" max="100" step="1" value="0"
         aria-describedby="clanki-volume-status" disabled>
  <output id="clanki-volume-value" for="clanki-volume-slider" aria-hidden="true">—</output>
  <small id="clanki-volume-status" role="status">Lädt …</small>
</div>"""


VOLUME_CSS = """\
.clanki-volume{display:grid;grid-template-columns:max-content clamp(3.75rem,11vw,6rem) 5ch;
  align-items:center;gap:0 .4rem;color:var(--pico-muted-color);font-size:.77rem;line-height:1.2}
.clanki-volume label{margin:0;color:inherit}
.clanki-volume input[type=range]{inline-size:100%;min-block-size:1.75rem;margin:0}
.clanki-volume output{text-align:end;font-variant-numeric:tabular-nums;white-space:nowrap}
.clanki-volume small{grid-column:1/-1;font-size:.72rem;max-inline-size:15rem;overflow-wrap:anywhere}
.clanki-volume small:empty{display:none}
"""


VOLUME_SCRIPT = """<script>
(() => {
    const slider = document.getElementById("clanki-volume-slider");
    if (!slider) return;
    const value = document.getElementById("clanki-volume-value");
    const status = document.getElementById("clanki-volume-status");
    let confirmed = null, queued = null, revision = 0;
    let sending = false, reading = false, changed = false, pointer = null;

    function display(state) {
        slider.disabled = !state;
        if (state) slider.value = state.percent;
        value.textContent = state ? state.percent + " %" : "—";
    }

    function showStatus(text) {
        if (status.textContent !== text) status.textContent = text;
    }

    async function request(options) {
        const response = await fetch("/volume", {
            cache: "no-store",
            signal: AbortSignal.timeout(2500),
            ...options,
        });
        const state = await response.json().catch(() => null);
        if (!response.ok) throw new Error(state?.error || "Lautstärke nicht verfügbar.");
        if (!state || !Number.isInteger(state.percent) || state.percent < 0 || state.percent > 100
            || typeof state.muted !== "boolean") {
            throw new Error("Ungültiger Lautstärkestatus.");
        }
        return state;
    }

    function canRefresh() {
        return !document.hidden && !sending && !changed && pointer === null && document.activeElement !== slider;
    }

    async function refresh() {
        if (reading || !canRefresh()) return;
        reading = true;
        const current = revision;
        try {
            const state = await request();
            if (current !== revision || !canRefresh()) return;
            confirmed = state;
            display(confirmed);
            showStatus(confirmed.muted ? "Stumm" : "");
        } catch (error) {
            if (current === revision && canRefresh()) showStatus(error.message);
        } finally {
            reading = false;
        }
    }

    async function sendChanges() {
        if (sending) return;
        sending = true;
        let error = null;
        while (queued !== null) {
            const percent = queued;
            queued = null;
            try {
                confirmed = await request({
                    method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({percent}),
                });
                error = null;
            } catch (failure) {
                error = failure;
            }
        }
        sending = false;
        if (!changed && pointer === null) display(confirmed);
        showStatus(error ? "Nicht gespeichert. " + error.message : confirmed?.muted ? "Stumm" : "");
    }

    slider.addEventListener("pointerdown", event => {
        if (event.isPrimary) pointer = event.pointerId;
    });
    function releasePointer(event) {
        if (event.pointerId === pointer) pointer = null;
    }
    window.addEventListener("pointerup", releasePointer);
    window.addEventListener("pointercancel", releasePointer);
    window.addEventListener("blur", () => { pointer = null; });
    slider.addEventListener("input", () => {
        changed = true;
        value.textContent = slider.value + " %";
    });
    slider.addEventListener("change", () => {
        changed = false;
        revision += 1;
        queued = slider.valueAsNumber;
        showStatus("Speichert …");
        sendChanges();
    });
    slider.addEventListener("blur", () => {
        if (changed) {
            changed = false;
            display(confirmed);
        }
        refresh();
    });
    document.addEventListener("visibilitychange", refresh);
    setInterval(refresh, 5000);
    refresh();
})();
</script>"""
