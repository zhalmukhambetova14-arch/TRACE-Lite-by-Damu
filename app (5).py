import io, os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib import colors as colors_
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Table, TableStyle

COLS = ["transaction_id", "timestamp", "sender", "receiver", "amount"]
ETHICS = "Risk score не является основанием обвинять человека или замораживать деньги. Решение принимает человек."
ERRORS = ("Где система может ошибаться: крупная покупка (например, машины) выглядит подозрительно; "
          "зарплатные и сборные счета похожи на транзит; ночные переводы бывают обычными.")

def level(s):
    return "высокий" if s >= 70 else "средний" if s >= 40 else "низкий"

ALIASES = {"sender": ["sender_id", "sender_account", "from_account", "from", "source", "account_from", "nameorig"],
           "receiver": ["receiver_id", "receiver_account", "to_account", "to", "recipient", "recipient_id",
                        "account_to", "destination", "namedest"]}

def read(file):
    file.seek(0)
    df = pd.read_csv(file, sep=None, engine="python", encoding="utf-8-sig", dtype=str)
    df.columns = df.columns.str.strip().str.lower()
    for need, names in ALIASES.items():
        found = [n for n in names if n in df.columns]
        if need not in df.columns and found:
            df = df.rename(columns={found[0]: need})
    return df.rename(columns={"sender_account_age_days": "sender_age_days",
                              "receiver_account_age_days": "receiver_age_days"})

def load(df):
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        raise ValueError("нет колонок: " + ", ".join(missing))
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed")
    if df[COLS].isna().any().any() or (df["amount"] <= 0).any():
        raise ValueError("есть пустые или неверные значения")
    if df["transaction_id"].duplicated().any():
        raise ValueError("transaction_id повторяются")
    return df.reset_index(drop=True)

CRITERIA = {1: "Возраст счёта", 2: "Быстрое движение денег", 3: "Структура переводов", 4: "Нетипичная активность"}

def score_of(signals):  # {(критерий, признак): (вес, текст)}
    miss = 1.0
    for c in CRITERIA:
        inside = 1.0
        for (crit, _), (w, _) in signals.items():
            if crit == c:
                inside *= 1 - w
        miss *= 1 - min(0.65, 1 - inside)  # один критерий сам не даёт высокий риск
    return round(100 * (1 - miss))

def top(signals):  # сначала самый сильный признак каждого критерия
    ranked = sorted(signals.items(), key=lambda x: -x[1][0])
    first = {}
    for key, value in ranked:
        first.setdefault(key[0], (key, value))
    chosen = list(first.values())[:3]
    chosen += [x for x in ranked if x not in chosen][:3 - len(chosen)]
    return "; ".join(f"{CRITERIA[k[0]]}: {v[1]}" for k, v in chosen) or "Необычных признаков нет"

def find_chains(df):  # A→B→C→D: быстрые переводы с похожей суммой
    out = defaultdict(list)
    for r in df.sort_values("timestamp", kind="stable").itertuples():
        out[r.sender].append(r)

    def walk(path):
        last, best = path[-1], path
        seen = {path[0].sender} | {x.receiver for x in path}
        if len(path) < 6:
            for n in out.get(last.receiver, []):
                if (pd.Timedelta(0) < n.timestamp - last.timestamp <= pd.Timedelta(hours=1)
                        and 0.6 <= n.amount / last.amount <= 1.05 and n.receiver not in seen):
                    best = max(best, walk(path + [n]), key=len)
        return best

    found, used = [], set()
    for r in df.sort_values("timestamp", kind="stable").itertuples():
        if r.transaction_id not in used:
            p = walk([r])
            if len(p) >= 3:
                used.update(x.transaction_id for x in p)
                found.append(p)
    return found

def chains(df):
    return [" → ".join([p[0].sender] + [x.receiver for x in p]) for p in find_chains(df)]

def analyze(df):
    rows = list(df.sort_values("timestamp", kind="stable").itertuples())
    signals = {r.Index: {} for r in rows}
    accounts = defaultdict(dict)
    sent, got = defaultdict(list), defaultdict(list)
    hour = pd.Timedelta(hours=1)

    def add(i, account, crit, kind, weight, text):
        for store in (signals[i], accounts[account]):
            if weight > store.get((crit, kind), (0, ""))[0]:
                store[(crit, kind)] = (weight, text)

    # возраст счёта известен по строкам, где он был отправителем (или получателем, если есть колонка)
    ages = {}
    for r in rows:
        for who, column in ((r.sender, "sender_age_days"), (r.receiver, "receiver_age_days")):
            age = pd.to_numeric(getattr(r, column, None), errors="coerce")
            if pd.notna(age):
                ages[who] = min(age, ages.get(who, age))
    is_new = lambda account: ages.get(account, 999) < 30
    large = df.amount.quantile(0.9)

    for r in rows:
        i, t, a, b = r.Index, r.timestamp, r.sender, r.receiver
        old = sent[a]

        # 1. возраст счёта
        for who in (a, b):
            if is_new(who):
                days = int(ages[who])
                add(i, who, 1, "new " + who, 0.22 + 0.2 * (1 - days / 30), f"счёту {who} всего {days} дн.")
                if r.amount >= large:
                    add(i, who, 1, "large", 0.3, f"новый счёт сразу проводит крупную сумму {r.amount:,.0f}")

        # 2. быстрое движение денег
        inbox = [x for x in got[a] if t - x.timestamp <= hour]
        total = sum(x.amount for x in inbox)
        if total and 0.6 <= r.amount / total <= 1.05:
            mins = int((t - inbox[-1].timestamp).total_seconds() // 60)
            close = max(0, 1 - abs(1 - r.amount / total) / 0.4)  # насколько суммы близки
            weight = 0.35 + 0.2 * (1 - mins / 60) + 0.1 * close
            add(i, a, 2, "out", weight, f"получено и отправлено дальше за {mins} мин ({r.amount / total:.0%} суммы)")
            for x in inbox:
                add(x.Index, a, 2, "in", weight - 0.1, f"получатель переслал деньги через {mins} мин")

        # 3. структура переводов
        recent = [x for x in old if t - x.timestamp <= hour]
        targets = {x.receiver for x in recent} | {b}
        if len(targets) >= 3:
            w = min(0.6, 0.35 + 0.07 * (len(targets) - 3))
            for x in recent + [r]:
                add(x.Index, a, 3, "out", w, f"один отправитель → {len(targets)} получателей за час")
        incoming = [x for x in got[b] if t - x.timestamp <= hour]
        senders = {x.sender for x in incoming} | {a}
        if len(senders) >= 3:
            w = min(0.6, 0.3 + 0.07 * (len(senders) - 3))
            for x in incoming + [r]:
                add(x.Index, b, 3, "in", w, f"{len(senders)} отправителей → один получатель за час")
        middle = [x for x in got[b] if t - x.timestamp <= 3 * hour] + [r]
        sources = defaultdict(dict)  # источник -> {посредник: перевод}
        for x in middle:
            for y in got[x.sender]:
                if pd.Timedelta(0) < x.timestamp - y.timestamp <= 3 * hour and y.sender != b:
                    sources[y.sender][x.sender] = (y, x)
        for source, parts in sources.items():
            if len(parts) >= 2:
                for pair in parts.values():
                    for x in pair:
                        add(x.Index, x.receiver, 3, "merge", 0.55,
                            f"деньги {source} разделены на {len(parts)} счёта и собраны на {b}")

        def back(node, after, path):  # путь b → ... → a замыкает круг
            for x in sent[node]:
                if x.timestamp > after and t - x.timestamp <= 24 * hour and 0.5 <= r.amount / x.amount <= 2:
                    if x.receiver == a:
                        return path + [x]
                    if len(path) < 3:
                        found = back(x.receiver, x.timestamp, path + [x])
                        if found:
                            return found
            return None

        loop = back(b, t - 24 * hour, [])
        if loop:
            for x in loop + [r]:
                add(x.Index, x.sender, 3, "loop", 0.5, f"круговая цепочка из {len(loop) + 1} переводов")

        # 4. нетипичная активность
        if len(recent) + 1 >= 3:
            n = len(recent) + 1
            add(i, a, 4, "burst", min(0.6, 0.35 + 0.07 * (n - 3)), f"{n} переводов за час")
        day = [x for x in old if t - x.timestamp <= 24 * hour]
        before = [x for x in old if t - x.timestamp > 24 * hour]
        if len(before) >= 3:
            days = max(1, (t - 24 * hour - before[0].timestamp) / (24 * hour))
            usual_day = max(1, len(before) / days)
            if len(day) + 1 >= 4 and len(day) + 1 >= 3 * usual_day:
                add(i, a, 4, "spike", 0.4, f"резкий рост активности: {len(day) + 1} операций за сутки")
        if len(old) >= 3:
            ratio = r.amount / pd.Series([x.amount for x in old]).median()
            if ratio >= 3:
                add(i, a, 4, "amount", min(0.6, 0.3 + 0.05 * (ratio - 3)), f"сумма в {ratio:.1f} раза больше обычной")
            for column, label, weight in (("city", "город", 0.12), ("channel", "канал", 0.1)):
                value = getattr(r, column, None)
                if isinstance(value, str) and value not in {getattr(x, column) for x in old}:
                    add(i, a, 4, column, weight, f"непривычный {label}: {value}")
        if t.hour >= 23 or t.hour < 5:
            add(i, a, 4, "night", 0.18, f"ночной перевод в {t:%H:%M}")
        sent[a].append(r)
        got[b].append(r)

    # признаки по целым цепочкам
    in_chains = defaultdict(list)
    for path in find_chains(df):
        names = [path[0].sender] + [x.receiver for x in path]
        mins = int((path[-1].timestamp - path[0].timestamp).total_seconds() // 60)
        new = sum(map(is_new, names))
        for x in path:
            add(x.Index, x.sender, 2, "chain", min(0.6, 0.25 + 0.07 * len(path)),
                f"цепочка через {len(names)} счетов за {mins} мин")
            if new >= 2:
                add(x.Index, x.sender, 1, "chain", 0.3, f"в цепочке {new} новых счёта")
        for name in names:
            in_chains[name].append(path)
    for name, paths in in_chains.items():
        if len(paths) >= 2:
            for path in paths:
                for x in path:
                    if name in (x.sender, x.receiver):
                        add(x.Index, name, 4, "many_chains", 0.35, f"счёт {name} в {len(paths)} цепочках")

    df = df.copy()
    df["risk_score"] = [score_of(signals[i]) for i in df.index]
    df["level"] = df["risk_score"].map(level)
    df["reasons"] = [top(signals[i]) for i in df.index]
    acc = pd.DataFrame([{"account": n, "risk_score": score_of(accounts[n]), "reasons": top(accounts[n])}
                        for n in sorted(set(df.sender) | set(df.receiver))])
    acc["level"] = acc["risk_score"].map(level)
    return df, acc.sort_values("risk_score", ascending=False)

def graph_of(df, acc, center, steps):
    g = nx.from_pandas_edgelist(df, "sender", "receiver", create_using=nx.DiGraph)
    near = nx.single_source_shortest_path_length(g.to_undirected(), center, cutoff=steps)
    score = dict(zip(acc.account, acc.risk_score))
    g = g.subgraph(sorted(near, key=lambda n: (near[n], -score[n]))[:40])
    pos = nx.spring_layout(g, seed=7)
    colors = ["#c1121f" if score[n] >= 70 else "#f4a300" if score[n] >= 40 else "#8d99ae" for n in g]
    return g, pos, colors

def figure(g, pos, colors):
    fig = go.Figure()
    for a, b in g.edges:
        fig.add_annotation(x=pos[b][0], y=pos[b][1], ax=pos[a][0], ay=pos[a][1], xref="x", yref="y",
                           axref="x", ayref="y", text="", showarrow=True, arrowhead=3, standoff=12)
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in g], y=[pos[n][1] for n in g], mode="markers+text",
                             text=list(g), textposition="top center", marker=dict(size=18, color=colors)))
    fig.update_layout(xaxis_visible=False, yaxis_visible=False, showlegend=False)
    return fig

def pdf(df, acc, account):
    path = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
    pdfmetrics.registerFont(TTFont("DejaVu", path))  # шрифт с кириллицей
    style = ParagraphStyle("n", fontName="DejaVu", fontSize=9, leading=13)
    g, pos, colors = graph_of(df, acc, account, 2)
    plt.figure(figsize=(8, 5))
    nx.draw(g, pos, node_color=colors, with_labels=True, font_size=8)
    image = io.BytesIO()
    plt.savefig(image, format="png", dpi=150)
    plt.close()
    image.seek(0)
    row = acc[acc.account == account].iloc[0]
    lines = [f"Счёт {account}: {row.risk_score}/100 ({row.level})", row.reasons, ETHICS]
    story = [Paragraph(x.replace("&", "&amp;").replace("<", "&lt;"), style) for x in lines]
    story.append(Image(image, width=450, height=281))
    for r in df[(df.sender == account) | (df.receiver == account)].itertuples():
        text = f"{r.transaction_id}: {r.sender} → {r.receiver}, {r.amount:,.0f}, score {r.risk_score}. {r.reasons}"
        story.append(Paragraph(text.replace("&", "&amp;").replace("<", "&lt;"), style))
    story.append(Paragraph(ERRORS, style))
    out = io.BytesIO()
    SimpleDocTemplate(out).build(story)
    return out.getvalue()

def build_pdf(title, tables, notes=()):
    path = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
    pdfmetrics.registerFont(TTFont("DejaVu", path))
    style = ParagraphStyle("n", fontName="DejaVu", fontSize=8, leading=11)
    head = ParagraphStyle("h", parent=style, fontSize=13, leading=20)
    cell = lambda v, st_=style: Paragraph(str(v).replace("&", "&amp;").replace("<", "&lt;"), st_)
    story = [cell(title, head)]
    for name, rows, widths in tables:
        story.append(cell(name, head))
        table = Table([[cell(v) for v in row] for row in rows], colWidths=widths, repeatRows=1)
        table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors_.grey),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(table)
    story += [cell(n) for n in notes]
    out = io.BytesIO()
    SimpleDocTemplate(out).build(story)
    return out.getvalue()

def suspicious_pdf(bad):
    rows = [["ID транзакции", "Risk score"]] + bad[["transaction_id", "risk_score"]].values.tolist()
    return build_pdf("TraceLite: подозрительные транзакции (70 и выше)",
                     [(f"Всего: {len(bad)}", rows, [200, 100])], [ETHICS])

def analyst_pdf(df, bad):
    summary = [["Показатель", "Значение"], ["Транзакций", len(df)],
               ["Общая сумма, тенге", f"{df.amount.sum():,.0f}"], ["Высокий риск (70-100)", len(bad)],
               ["Средний риск (40-69)", int(df.risk_score.between(40, 69).sum())],
               ["Низкий риск (0-39)", int((df.risk_score < 40).sum())]]
    details = [["ID", "Отправитель → получатель", "Сумма", "Score", "Причины"]]
    for r in bad.itertuples():
        details.append([r.transaction_id, f"{r.sender} → {r.receiver}", f"{r.amount:,.0f}", r.risk_score, r.reasons])
    found = [["Цепочки посредников"]] + [[c] for c in (chains(df)[:20] or ["Не найдены"])]
    return build_pdf("TraceLite: отчёт для аналитика",
                     [("Сводка", summary, [200, 150]),
                      ("Подозрительные транзакции", details, [55, 105, 55, 35, 200]),
                      ("Связи между счетами", found, [450])],
                     [ETHICS, ERRORS])

st.set_page_config(page_title="TraceLite", layout="wide")
st.markdown("<h1 style='color:#c1121f'>TraceLite</h1>", unsafe_allow_html=True)
st.caption("Follow the money, reveal the network, protect the people.")
st.info(ETHICS)
file = st.file_uploader("Загрузить файл с транзакциями (CSV)", type="csv")
if not file:
    st.stop()
try:
    raw = read(file)
    missing = [c for c in COLS if c not in raw.columns]
    if missing:
        st.warning("Выберите, какие колонки что означают")
        st.dataframe(raw.head(), hide_index=True)
        free = [c for c in raw.columns if c not in COLS]
        names = {"sender": "Отправитель (кто платит)", "receiver": "Получатель (кому платят)"}
        chosen = {c: st.selectbox(names.get(c, c), free, index=None, key=f"col_{c}") for c in missing}
        if None in chosen.values() or len(set(chosen.values())) < len(chosen):
            st.stop()
        raw = raw.rename(columns={v: k for k, v in chosen.items()})
    data = load(raw)
except Exception as e:
    st.error(f"Ошибка файла: {e}")
    st.stop()

df, acc = analyze(data)
st.success("Файл загружен без ошибок")
c1, c2, c3 = st.columns(3)
c1.metric("Транзакций", len(df))
c2.metric("Счетов", len(acc))
c3.metric("Общая сумма", f"{df.amount.sum():,.0f}")
st.dataframe(df.sort_values("risk_score", ascending=False), hide_index=True)
st.download_button("Скачать results.csv", df[["transaction_id", "risk_score"]].to_csv(index=False),
                   "results.csv", "text/csv")

st.subheader("Подозрительные транзакции (70 и выше)")
bad = df[df.risk_score >= 70].sort_values("risk_score", ascending=False)
two = bad[["transaction_id", "risk_score"]]
st.write(f"Найдено: {len(bad)}")
st.dataframe(two, hide_index=True)
st.download_button("Подозрительные: PDF", suspicious_pdf(bad), "suspicious.pdf", "application/pdf")
st.download_button("Подозрительные: CSV", two.to_csv(index=False), "suspicious.csv", "text/csv")
st.download_button("Отчёт для аналитика (PDF)", analyst_pdf(df, bad), "analyst_report.pdf", "application/pdf")

st.subheader("Счета и граф связей")
st.dataframe(acc, hide_index=True)
account = st.selectbox("Счёт", acc.account.tolist())
steps = st.radio("Шагов от счёта", [1, 2], horizontal=True)
row = acc[acc.account == account].iloc[0]
st.write(f"**{row.risk_score}/100, {row.level}.** {row.reasons}")
st.plotly_chart(figure(*graph_of(df, acc, account, steps)))

marks = st.session_state.setdefault("marks", set())
if st.button("Отметить для проверки"):
    marks.add(account)
if marks:
    st.write("Отмечены:", ", ".join(sorted(marks)))
st.download_button("Отчёт по выбранному счёту (PDF)", pdf(df, acc, account), "report.pdf", "application/pdf")

st.subheader("Цепочки посредников")
for chain in chains(df) or ["Не найдены"]:
    st.text(chain)
