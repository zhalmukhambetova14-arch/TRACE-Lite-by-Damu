set_page_config(page_title="TraceLite", layout="wide")
st.markdown("<h1 style=‘color:#c1121f’>TraceLite</h1>", unsafe_allow_html=True)
st.caption("Follow the money, reveal the network, protect the people.")
st.info(ETHICS)
file = st.file_uploader("Загрузить файл с транзакциями (CSV)", type="csv")
if not file:
    st.stop()
try:
    data = load(file)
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

st.subheader("Счета и граф связей")
st.dataframe(acc, hide_index=True)
account = st.selectbox("Счёт", acc.account.tolist())
steps = st.radio("Шагов от счёта", [1, 2], horizontal=True)
row = acc[acc.account == account].iloc[0]
st.write(f"**{row.risk_score}/100, {row.level}.** {row.reasons}"
st.plotly_chart(figure(*graph_of(df, acc, account, steps)))

marks = st.session_state.setdefault("marks", set())
if st.button("Отметить для проверки"):
    marks.add(account)
if marks:
    st.write("Отмечены:", ", ".join(sorted(marks)))
st.download_button("Скачать отчёт PDF", pdf(df, acc, account), "report.pdf", "application/pdf")

st.subheader("Цепочки посредников")
for chain in chains(df) or ["Не найдены"]:
    st.text(chain)
