"""Headless, local progress display for the live interval collector."""

import base64
from datetime import datetime, timezone
from html import escape
from io import BytesIO
import os

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


COLORS = ("#176D9D", "#A44321", "#20816C", "#77529A", "#99671D", "#465581")
INK = "#172B3E"
MUTED = "#516374"
SOURCES = {"corpus": "Корпусные тексты", "generated": "Сгенерированные тексты"}
STATUS = {"running": "Идёт расчёт", "stopped": "Остановлен", "complete": "Цель достигнута",
          "incomplete": "Цель не достигнута", "failed": "Ошибка"}


def number(value):
    if value is None:
        return "—"
    if 0 < abs(value) < 0.001:
        return f"{value:.2g}".replace(".", ",")
    return f"{value:,.4f}".rstrip("0").rstrip(".").replace(",", " ").replace(".", ",")


def chart(settings, histories):
    maximum = max((row["wall_seconds"] for rows in histories.values() for row in rows), default=0)
    unit, scale = ("ч", 3600) if maximum >= 3600 else ("мин", 60) if maximum >= 120 else ("с", 1)
    fig = Figure(figsize=(12.8, 5.6), dpi=135)
    axes = fig.subplots(1, 2, sharex=True)
    fig.subplots_adjust(left=.085, right=.97, bottom=.185, top=.75, wspace=.26)
    fig.text(.085, .94, "Как сужается интервал правдоподобия", fontsize=21,
             color=INK, fontweight="bold", va="top")
    fig.text(.085, .84, f"iLLaDA · {settings['n']} токенов · log U − log L на каждом раунде",
             fontsize=11, color=MUTED)
    epsilon = settings["epsilon"]
    for ax, (source, title) in zip(axes, SOURCES.items()):
        ax.set_title(title, fontsize=14, fontweight="bold", color=INK, loc="left", pad=12)
        ax.set_facecolor("#FAFCFE")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#BDCCD8")
        ax.grid(color="#E0E8EF", lw=.9)
        ax.tick_params(length=0, pad=7, colors=MUTED)
        ax.set_xlabel(f"Время поиска на текст, {unit}", labelpad=10, color=INK)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=3))
        ax.set_xlim(0, max(1, maximum / scale) * 1.05)
        ax.ticklabel_format(style="plain", useOffset=False, axis="y")
        for name, rows in histories.items():
            if not name.endswith("-" + source):
                continue
            data = [(r["wall_seconds"] / scale, r["width_nats"]) for r in rows if r["width_nats"] is not None]
            if not data:
                continue
            prompt = name.split("-")[0]
            color = COLORS[int(prompt) % len(COLORS)]
            x, y = zip(*data)
            ax.step(x, y, where="post", linewidth=2.2, color=color,
                    label=f"{prompt}    {number(y[-1])} нат")
            ax.scatter(x[-1], y[-1], color=color, s=39, edgecolor="white", zorder=4)
        if ax.lines:
            ax.margins(y=.15)
            low, high = ax.get_ylim()
            ax.set_ylim(max(0, low), max(high, epsilon * 1.2))
            if low <= epsilon:
                ax.axhline(epsilon, color="#20816C", lw=1.1, linestyle="--")
            ax.legend(loc="best", fontsize=9, framealpha=.92, labelcolor=INK)
        else:
            ax.text(.5, .5, "Ожидаем первую конечную оценку", transform=ax.transAxes,
                    ha="center", color=MUTED)
    axes[0].set_ylabel("Зазор, нат", labelpad=10, color=INK)
    fig.text(.085, .035, f"Цель  ε = {number(epsilon)} нат. В легенде указаны номер промпта и текущий зазор.",
             color=MUTED, fontsize=10)
    with BytesIO() as data:
        fig.savefig(data, format="png")
        return data.getvalue()


def render(out, summary, histories):
    directory = out / "progress"
    directory.mkdir(exist_ok=True)
    png = chart(summary["settings"], histories)
    rows = []
    for name in sorted(histories):
        points = histories[name]
        if not points:
            rows.append(f"<tr><td>{escape(name)}</td><td colspan='6'>В очереди</td></tr>")
            continue
        point = points[-1]
        status = "Цель достигнута" if point["within_epsilon"] else point["stop_reason"] or "В работе"
        rows.append(f"<tr><td>{escape(name)}</td><td>{number(point['wall_seconds'])}</td>"
                    f"<td>{number(point['unique_states'])}</td><td>{number(point['log_lower'])}</td>"
                    f"<td>{number(point['log_upper'])}</td><td><b>{number(point['width_nats'])}</b></td>"
                    f"<td>{escape(status)}</td></tr>")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    status = STATUS[summary["status"]]
    refresh = '<meta http-equiv="refresh" content="15">' if summary["status"] == "running" else ""
    page = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>iLLaDA · {status}</title><style>
body {{color:#172B3E;max-width:1180px;margin:2rem auto;padding:0 1rem;font:16px system-ui}}
img {{width:100%;display:block}} section {{overflow:auto}} table {{width:100%;border-collapse:collapse}}
td,th {{padding:.7rem;text-align:right;white-space:nowrap;border-bottom:1px solid #dfe7ef;font-variant-numeric:tabular-nums}}
td:first-child,th:first-child {{text-align:left}} th,p {{color:#516374}}
</style></head><body>
<p><b>{status}</b> · {stamp} · {escape(summary['settings']['interval_search'])}</p>
<img src="data:image/png;base64,{base64.b64encode(png).decode('ascii')}" alt="Зазор по времени">
<section><table><thead><tr><th>Текст</th><th>Поиск, с</th><th>Состояния</th>
<th>log L</th><th>log U</th><th>Зазор, нат</th><th>Статус</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></section></body></html>"""
    for name, content in (("width-vs-time.png", png), ("index.html", page.encode("utf-8"))):
        path = directory / name
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(content)
        os.replace(tmp, path)
