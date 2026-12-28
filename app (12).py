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

WEAK = {"city", "channel"}  # слабые признаки: не могут быть главной причиной
RULES = {"Прыжки по городам": [(4, "jump")],
         "Круговой перевод": [(3, "loop")],
         "Транзитный счёт": [(2, "out"), (2, "in"), (2, "chain")],
         "Много транзакций": [(4, "burst"), (4, "spike")]}

def combine_criteria(signals):
    miss = 1.0
    for c in CRITERIA:
        inside = 1.0
        for (crit, _), (w, _) in signals.items():
            if crit == c:
                inside *= 1 - w
        miss *= 1 - min(0.65, 1 - inside)  # один критерий сам не даёт высокий риск
    return round(100 * (1 - miss))

def score_of(signals):  # {(критерий, признак): (вес, текст)}
    strong = {k: v for k, v in signals.items() if k[1] not in WEAK}
    base, full = combine_criteria(strong), combine_criteria(signals)
    if not strong:
        return min(full, 20)
    return full if base >= 70 else min(full, 69)  # слабые не делают риск высоким

def top(signals):  # главные причины вперёд, канал и город в конце
    ranked = sorted(signals.items(), key=lambda x: (x[0][1] in WEAK, -x[1][0]))
    first = {}
    for key, value in ranked:
        if key[1] not in WEAK:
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
                add(i, who, 1, "new" if who == a else "new_receiver", 0.22 + 0.2 * (1 - days / 30), f"счёту {who} всего {days} дн.")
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
                if x.timestamp > after and t - x.timestamp <= 24 * hour and 0.7 <= r.amount / x.amount <= 1.3:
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
                add(x.Index, x.sender, 3, "loop", 0.6, f"круговая цепочка из {len(loop) + 1} переводов")

        # 4. нетипичная активность
        if len(recent) + 1 >= 3:
            n = len(recent) + 1
            add(i, a, 4, "burst", min(0.6, 0.35 + 0.07 * (n - 3)), f"{n} переводов за час")
        place = getattr(r, "city", None)  # прыжки по городам: разные города за час
        if isinstance(place, str):
            jumps = [x for x in recent if isinstance(x.city, str) and x.city != place]
            if jumps:
                last = jumps[-1]
                mins = int((t - last.timestamp).total_seconds() // 60)
                weight = 0.45 + 0.15 * (1 - mins / 60)
                for x in (last, r):
                    add(x.Index, a, 4, "jump", weight, f"прыжок по городам: {last.city} → {place} за {mins} мин")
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
            for column, label, weight in (("city", "город", 0.07), ("channel", "канал", 0.05)):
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
    for rule, keys in RULES.items():
        df[rule] = ["✅" if any(k in signals[i] for k in keys) else "" for i in df.index]
    acc = pd.DataFrame([{"account": n, "risk_score": score_of(accounts[n]), "reasons": top(accounts[n])}
                        for n in sorted(set(df.sender) | set(df.receiver))])
    acc["level"] = acc["risk_score"].map(level)
    return df, acc.sort_values(["risk_score", "account"], ascending=[False, True])

def graph_of(df, acc, center, steps):
    g = nx.from_pandas_edgelist(df, "sender", "receiver", create_using=nx.DiGraph)
    score = dict(zip(acc.account, acc.risk_score))
    order = lambda n: (-score[n], n)
    column, frontier = {center: 0}, [center]
    for _ in range(steps):  # слева кто платил, справа кому платили
        nxt = []
        for n in frontier:
            for m, shift in [(m, 1) for m in sorted(g.successors(n), key=order)] + \
                            [(m, -1) for m in sorted(g.predecessors(n), key=order)]:
                if m not in column and len(column) < 40:
                    column[m] = column[n] + shift
                    nxt.append(m)
        frontier = nxt
    pos = {center: (0, 0)}
    for x in set(column.values()):
        names = sorted((n for n in column if column[n] == x and n != center), key=order)
        for k, n in enumerate(names):  # чем выше риск, тем выше на графе
            pos[n] = (x, -(k + 1) if x == 0 else (len(names) - 1) / 2 - k)
    g = g.subgraph(column)
    colors = ["#c1121f" if score[n] >= 70 else "#f4a300" if score[n] >= 40 else "#8d99ae" for n in g]
    return g, pos, colors, center

def figure(g, pos, colors, center):
    fig = go.Figure()
    for a, b in g.edges:
        mine = center in (a, b)
        fig.add_annotation(x=pos[b][0], y=pos[b][1], ax=pos[a][0], ay=pos[a][1], xref="x", yref="y",
                           axref="x", ayref="y", text="", showarrow=True, arrowhead=3, standoff=14,
                           arrowcolor="#1d4ed8" if mine else "#bbb", arrowwidth=2.5 if mine else 1)
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in g], y=[pos[n][1] for n in g], mode="markers+text",
        text=[("🔖 " if n in st.session_state.get("marks", set()) else "") + (f"<b>★ {n} (выбран)</b>" if n == center else n) for n in g], textposition="top center",
        marker=dict(size=[36 if n == center else 18 for n in g], color=colors,
                    symbol=["star" if n == center else "circle" for n in g],
                    line=dict(width=[4 if n == center else 0 for n in g], color="#1d4ed8"))))
    fig.update_layout(xaxis_visible=False, yaxis_visible=False, showlegend=False,
                      height=max(450, 45 * len(g)))
    return fig

def own_notes(df):  # почему признаки подозрительны и что они нашли
    why = {"Прыжки по городам": "человек не может так быстро переехать, возможно, доступ к счёту есть у посторонних",
           "Круговой перевод": "деньги возвращаются отправителю, так путают следы и имитируют обычные расчёты"}
    notes = []
    for rule, text in why.items():
        found = df[df[rule] == "✅"]
        if len(found):
            best = found.sort_values("risk_score", ascending=False).iloc[0]
            example = f"Пример: {best.transaction_id}, risk score {best.risk_score}. Найдено операций: {len(found)}."
        else:
            example = "В этом файле таких операций не найдено."
        notes.append(f"Признак «{rule}»: {text}. {example}")
    return notes

def account_table(df, account):
    own = df[(df.sender == account) | (df.receiver == account)].sort_values("timestamp")
    return own[["transaction_id", "timestamp", "sender", "receiver", "amount", "risk_score", "reasons"]]

def graph_png(df, acc, account):
    g, pos, colors, center = graph_of(df, acc, account, 2)
    plt.figure(figsize=(8, 5))
    nx.draw_networkx_edges(g, pos, arrowsize=16, node_size=400, edge_color="#777")
    nx.draw_networkx_nodes(g, pos, node_color=colors, node_size=[650 if n == center else 250 for n in g],
                           edgecolors=["#1d4ed8" if n == center else "white" for n in g], linewidths=3)
    for name, xy in pos.items():
        plt.annotate(f"★ {name} (выбран)" if name == center else name, xy, xytext=(0, 14),
                     textcoords="offset points", ha="center", fontsize=8,
                     fontweight="bold" if name == center else "normal")
    plt.axis("off")
    plt.margins(0.15)
    image = io.BytesIO()
    plt.savefig(image, format="png", dpi=150, bbox_inches="tight")
    plt.close()
    image.seek(0)
    return image

def pdf(df, acc, account):
    row = acc[acc.account == account].iloc[0]
    head = ["ID", "Время", "От", "Кому", "Сумма", "Score", "Причины"]
    rows = [head] + [[r.transaction_id, f"{r.timestamp:%d.%m %H:%M}", r.sender, r.receiver,
                      f"{r.amount:,.0f}", r.risk_score, r.reasons]
                     for r in account_table(df, account).itertuples()]
    return build_pdf(f"TraceLite: отчёт по счёту {account}",
                     [("Транзакции счёта", rows, [52, 44, 58, 58, 50, 38, 200])],
                     [*own_notes(df), ETHICS, ERRORS],
                     intro=[f"Risk score: {row.risk_score}/100 ({row.level}). {row.reasons}"],
                     image=graph_png(df, acc, account))

def transaction_pdf(df, acc, tx_id):
    r = df[df.transaction_id == tx_id].iloc[0]
    rows = [["Поле", "Значение"], ["ID", tx_id], ["Дата и время", r.timestamp], ["Отправитель", r.sender],
            ["Получатель", r.receiver], ["Сумма", f"{r.amount:,.0f}"], ["Risk score", f"{r.risk_score}/100"],
            ["Уровень", r.level], ["Причины", r.reasons]]
    return build_pdf(f"TraceLite: отчёт по транзакции {tx_id}", [("Данные", rows, [120, 330])],
                     [*own_notes(df), ETHICS, ERRORS], image=graph_png(df, acc, r.sender))

def build_pdf(title, tables, notes=(), intro=(), image=None):
    path = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
    pdfmetrics.registerFont(TTFont("DejaVu", path))
    style = ParagraphStyle("n", fontName="DejaVu", fontSize=8, leading=11)
    head = ParagraphStyle("h", parent=style, fontSize=13, leading=20)
    cell = lambda v, st_=style: Paragraph(str(v).replace("&", "&amp;").replace("<", "&lt;"), st_)
    story = [cell(title, head)] + [cell(x) for x in intro]
    if image:
        story.append(Image(image, width=450, height=281))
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

def suspicious_pdf(bad, df):
    rows = [["ID транзакции", "Risk score"]] + bad[["transaction_id", "risk_score"]].values.tolist()
    return build_pdf("TraceLite: подозрительные транзакции (70 и выше)",
                     [(f"Всего: {len(bad)}", rows, [200, 100])], [*own_notes(df), ETHICS, ERRORS])

st.set_page_config(page_title="TraceLite", layout="wide")
STYLE = """
<style>
.block-container {max-width: 1150px; padding-top: 3.5rem;}
.hero {background: linear-gradient(135deg, #3d0008, #c1121f 70%, #ff4d5a); border-radius: 24px;
       padding: 48px 32px; text-align: center; box-shadow: 0 16px 40px rgba(193,18,31,.35); margin-bottom: 20px;}
.hero h1 {color: #fff; font-size: clamp(3rem, 10vw, 5.5rem); margin: 0; letter-spacing: 2px;}
.hero p {color: #ffe3e5; font-size: 1.1rem; margin: 8px 0 0;}
h3 {border-left: 6px solid #c1121f; padding-left: 12px !important; margin-top: 2rem !important;}
[data-testid="stMetric"] {border: 1px solid rgba(193,18,31,.35); border-top: 5px solid #c1121f;
       border-radius: 16px; padding: 14px 16px; background: rgba(193,18,31,.06);}
[data-testid="stFileUploader"] section {border: 2px dashed #c1121f; border-radius: 18px;}
.stButton button, .stDownloadButton button {background: linear-gradient(135deg, #c1121f, #e63946);
       color: #fff; border: 0; border-radius: 30px; padding: 10px 26px; font-weight: 700; transition: .2s;}
.stButton button:hover, .stDownloadButton button:hover {color: #fff; transform: translateY(-2px);
       box-shadow: 0 8px 20px rgba(193,18,31,.4);}
[data-testid="stDataFrame"] {border: 1px solid rgba(193,18,31,.3); border-radius: 14px; overflow: hidden;}
[data-baseweb="tab-list"] {gap: 8px; flex-wrap: wrap;}
button[data-baseweb="tab"] {border: 1px solid rgba(193,18,31,.35); border-radius: 30px; padding: 8px 18px; height: auto;}
button[data-baseweb="tab"][aria-selected="true"] {background: #c1121f; color: #fff;}
button[data-baseweb="tab"][aria-selected="true"] p {color: #fff;}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {display: none;}
.note {border-left: 6px solid #c1121f; background: rgba(193,18,31,.07); border-radius: 12px; padding: 14px 18px; margin-bottom: 18px;}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)
st.markdown("<div class='hero'><h1>TraceLite</h1>"
            "<p>Follow the money, reveal the network, protect the people.</p></div>", unsafe_allow_html=True)
st.markdown(f"<div class='note'>🛡️ {ETHICS}</div>", unsafe_allow_html=True)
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
width = df.transaction_id.str.len().max()  # по порядку: T2 раньше T10
df = df.sort_values("transaction_id", key=lambda x: x.str.zfill(width))
LABELS = {"transaction_id": "ID транзакции", "timestamp": "Дата и время", "sender": "Отправитель",
          "receiver": "Получатель", "amount": "Сумма", "account": "Счёт", "level": "Уровень",
          "reasons": st.column_config.TextColumn("Причины", width="large"),
          "risk_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%d")}

marks = st.session_state.setdefault("marks", set())  # отмеченные счета и транзакции

def highlight(data):  # отмеченные строки наверху и жёлтым
    mine = data.transaction_id.isin(marks) | data.sender.isin(marks) | data.receiver.isin(marks)
    view = data.copy()
    view.insert(0, "Отметка", ["🔖" if m else "" for m in mine])
    view = view.sort_values("Отметка", ascending=False, kind="stable")
    return view.style.apply(lambda r: ["background-color: #ffe066; color: #111" if r["Отметка"] else ""] * len(r),
                            axis=1)

def highlight_accounts(data):
    mine = data.account.isin(marks)
    view = data.copy()
    view.insert(0, "Отметка", ["🔖" if m else "" for m in mine])
    return view.style.apply(lambda r: ["background-color: #ffe066; color: #111" if r["Отметка"] else ""] * len(r),
                            axis=1)

def mark_button(name, key):  # отметить или снять отметку
    st.button(f"❌ Снять отметку: {name}" if name in marks else f"🔖 Отметить для проверки: {name}", key=key,
              on_click=marks.symmetric_difference_update, args=({name},))

def table_button(title, key, data):  # таблица открывается и закрывается кнопкой
    opened = st.session_state.get(key, False)
    st.button(f"{'🔼 Скрыть' if opened else '📋 Показать'}: {title}", key=f"button_{key}",
              on_click=lambda: st.session_state.update({key: not opened}))
    if opened:
        st.dataframe(data, hide_index=True, column_config=LABELS)

bad = df[df.risk_score >= 70].sort_values("risk_score", ascending=False, kind="stable")
info = {r.account: f"{r.account} · риск {r.risk_score} ({r.level})" for r in acc.itertuples()}

st.success("Файл загружен без ошибок")
for col, (label, value) in zip(st.columns(4), [("💳 Транзакций", len(df)), ("👤 Счетов", len(acc)),
                                               ("💰 Общая сумма", f"{df.amount.sum():,.0f}"),
                                               ("🚨 Подозрительных", len(bad))]):
    with col:
        st.metric(label, value)

with st.container(border=True):
    st.markdown("**📥 Файл results.csv**: ID всех транзакций по порядку и risk_score")
    st.download_button("Скачать results.csv", df[["transaction_id", "risk_score"]].to_csv(index=False),
                       "results.csv", "text/csv", type="primary")

with st.container(border=True):  # блок всегда на месте, поэтому вкладки не сбрасываются
    st.markdown(f"**🔖 Отмечено для проверки: {len(marks)}**")
    if not marks:
        st.caption("Нажмите «Отметить для проверки» у транзакции или счёта, и они появятся здесь.")
    else:
        my_accounts = acc[acc.account.isin(marks)]
        if len(my_accounts):
            st.dataframe(highlight_accounts(my_accounts), hide_index=True, column_config=LABELS)
        rows = df[df.transaction_id.isin(marks) | df.sender.isin(marks) | df.receiver.isin(marks)]
        st.dataframe(highlight(rows), hide_index=True, column_config=LABELS)

tab_bad, tab_all, tab_graph, tab_report = st.tabs(
    ["🚨 Подозрительные", "📄 Все транзакции", "🕸️ Счета и граф", "📑 Отчёт аналитика"])

with tab_bad:
    st.subheader("Подозрительные транзакции по 4 признакам")
    for col, rule in zip(st.columns(4), RULES):
        with col:
            st.metric(rule, int((bad[rule] == "✅").sum()))
    chosen = st.selectbox("Показать по признаку", ["Все"] + list(RULES))
    shown = bad if chosen == "Все" else bad[bad[chosen] == "✅"]
    st.caption("Отсортировано по риску: сверху самые опасные. Прыжки по городам: переводы из разных городов за час.")
    columns = ["transaction_id", "sender", "receiver", "risk_score", *RULES, "reasons"]
    table_button("подозрительные транзакции", "open_bad", highlight(shown[columns]) if marks else shown[columns])
    if len(shown):
        picked = st.selectbox("Транзакция для проверки", shown.transaction_id.tolist())
        mark_button(picked, "mark_bad")
    st.download_button("⬇️ Подозрительные транзакции (PDF)", suspicious_pdf(bad, df), "suspicious.pdf", "application/pdf")

with tab_all:
    st.subheader("Все транзакции: score, уровень и причины")
    if marks:
        st.info(f"🔖 Отмечено: {', '.join(sorted(marks))}. Эти строки подсвечены жёлтым и стоят сверху.")
    table_button("все транзакции", "open_all", highlight(df) if marks else df)
    st.download_button("⬇️ Скачать эту таблицу (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                       "transactions_details.csv", "text/csv")

with tab_graph:
    st.subheader("Счета и граф связей")
    table_button("все счета", "open_accounts", highlight_accounts(acc) if marks else acc)
    left, right = st.columns([3, 1])
    with left:
        st.caption("Счета в списке идут по риску: сверху самые опасные.")
        account = st.selectbox("Счёт", acc.account.tolist(), format_func=info.get)
    with right:
        steps = st.radio("Шагов от счёта", [1, 2], horizontal=True)
    row = acc[acc.account == account].iloc[0]
    with st.container(border=True):
        st.write(f"**{row.risk_score}/100, {row.level}.** {row.reasons}")
        mark_button(account, "mark_account")
    st.caption("★ выбранный счёт. Слева те, кто переводил деньги, справа те, кому переводили. Выше на графе значит выше риск.")
    view = graph_of(df, acc, account, steps)
    with st.container(border=True):
        st.plotly_chart(figure(*view))
    near = acc[acc.account.isin(view[0].nodes)][["account", "risk_score", "level"]]
    table_button("счета на графе по риску", "open_near", highlight_accounts(near) if marks else near)
    st.subheader("Цепочки посредников")
    found = chains(df)
    for chain in sorted(found, key=lambda c: account not in c.split(" → ")):  # сначала с выбранным счётом
        with st.container(border=True):
            st.markdown(" → ".join(f":blue-background[**★ {n}**]" if n == account else n for n in chain.split(" → ")))
    if not found:
        st.write("Не найдены")

with tab_report:
    st.subheader("Отчёт для аналитика")
    mode = st.radio("Отчёт по", ["счёту", "транзакции"], horizontal=True)
    if mode == "счёту":
        name = st.selectbox("Выберите счёт", acc.account.tolist(), format_func=info.get, key="report_account")
        export = account_table(df, name)
    else:
        name = st.selectbox("Выберите транзакцию",
                            df.sort_values("risk_score", ascending=False, kind="stable").transaction_id.tolist())
        export = df[df.transaction_id == name]
        one = export.iloc[0]
        st.write(f"**{one.risk_score}/100, {one.level}.** {one.sender} → {one.receiver}, {one.amount:,.0f}. {one.reasons}")

    marked = name in marks  # кнопка отмечает и снимает отметку
    st.button("❌ Снять отметку" if marked else "🔖 Отметить для проверки", key="mark_button",
              on_click=marks.symmetric_difference_update, args=({name},))
    if marked:
        st.success(f"{name} отмечен для проверки. Смотрите вкладку «Все транзакции».")
    if marks:
        st.write("Отмечены:", ", ".join(sorted(marks)))

    kind = st.radio("Формат отчёта", ["PDF", "CSV"], horizontal=True)
    if kind == "CSV":
        report, mime = export.to_csv(index=False).encode("utf-8-sig"), "text/csv"
    elif mode == "счёту":
        report, mime = pdf(df, acc, name), "application/pdf"
    else:
        report, mime = transaction_pdf(df, acc, name), "application/pdf"
    st.download_button("⬇️ Скачать отчёт", report, f"report_{name}.{kind.lower()}", mime)
