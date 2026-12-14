from itertools import combinations
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore", category=UserWarning)

# 設定中文字型（同時支援雲端 Linux 與本機 Windows）
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 1. 網頁基本設定
st.set_page_config(page_title="咖啡廳營運與顧客數據儀表板", layout="wide")
st.title("☕ 咖啡廳營運與顧客數據分析儀表板")
st.markdown("整合顧客結構、會員消費、門市坪效、品類銷售、購物籃關聯與時段營運節奏。")


# 2. 直接從同資料夾讀取 5 個 CSV 檔案
@st.cache_data
def load_data():
    df_cust = pd.read_csv("customer.csv")
    df_gen = pd.read_csv("generations.csv")
    df_sales = pd.read_csv("sales receipts.csv")
    df_outlet = pd.read_csv("sales_outlet.csv")
    df_prod = pd.read_csv("product.csv")

    # 顧客前處理
    df_cust["home_store"] = df_cust["home_store"].astype(str)
    ref_date = pd.Timestamp("2019-04-30")
    df_cust["age"] = ((ref_date - pd.to_datetime(df_cust["birthdate"])).dt.days / 365.25).astype(int)
    age_bins = [0, 19, 29, 39, 49, 59, 69, 120]
    age_labels = ["19歲以下", "20-29歲", "30-39歲", "40-49歲", "50-59歲", "60-69歲", "70歲以上"]
    df_cust["age_group"] = pd.cut(df_cust["age"], bins=age_bins, labels=age_labels)
    df_cust = df_cust.merge(df_gen, on="birth_year", how="left")

    # 合併交易、顧客、商品
    df_merged = pd.merge(
        df_sales,
        df_cust[["customer_id", "gender", "home_store", "age", "age_group", "generation"]],
        on="customer_id",
        how="left",
    )
    cols_to_add = [c for c in df_prod.columns if c not in df_merged.columns or c == "product_id"]
    df_merged = df_merged.merge(df_prod[cols_to_add], on="product_id", how="left")

    member_ids = set(df_cust["customer_id"].dropna())
    df_merged["member_type"] = np.where(
        df_merged["customer_id"].isin(member_ids), "已綁定會員", "未綁定／非會員"
    )
    df_merged["quantity"] = pd.to_numeric(df_merged["quantity"], errors="coerce").fillna(1)

    # 時間處理
    dt = pd.to_datetime(
        df_merged["transaction_date"].astype(str) + " " + df_merged["transaction_time"].astype(str),
        errors="coerce",
    )
    df_merged["hour"] = dt.dt.hour

    return df_cust, df_sales, df_outlet, df_merged


df_cust, df_sales, df_outlet, df_merged = load_data()

# 3. 頂部 KPI 指標卡
col1, col2, col3, col4 = st.columns(4)
col1.metric("總銷售金額", f"${df_merged['line_item_amount'].sum():,.2f}")
col2.metric("總訂單數", f"{df_merged['transaction_id'].nunique():,}")
col3.metric("總交易明細筆數", f"{len(df_merged):,}")
col4.metric("註冊會員數", f"{len(df_cust):,}")

st.divider()

# 4. 建立分頁展示各模組
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "👥 顧客結構",
    "💳 會員與分層消費",
    "🏪 門市規模與坪效",
    "🍰 品類與熱銷 TOP 10",
    "🛒 購物籃與杯型偏好",
    "⏰ 時段營運節奏",
])

# ==================== Tab 1: 顧客結構 ====================
with tab1:
    st.subheader("顧客基本輪廓分布")
    c1, c2 = st.columns(2)

    with c1:
        store_counts = df_cust["home_store"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        store_counts.plot(kind="bar", color="#4C72B0", ax=ax)
        ax.set_title("各常去門市（home_store）顧客數")
        ax.set_xlabel("門市代號")
        ax.set_ylabel("顧客數")
        ax.tick_params(axis="x", rotation=0)
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        gender_counts = df_cust["gender"].value_counts(dropna=False)
        fig, ax = plt.subplots(figsize=(6, 4))
        gender_counts.plot(kind="bar", color=["#4C72B0", "#DD8452", "#55A868"], ax=ax)
        ax.set_title("顧客性別分布")
        ax.set_xlabel("性別")
        ax.set_ylabel("顧客數")
        ax.tick_params(axis="x", rotation=0)
        st.pyplot(fig)
        plt.close(fig)

    age_counts = df_cust["age_group"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 4))
    age_counts.plot(kind="bar", color="#2A9D8F", ax=ax)
    ax.set_title("顧客年齡層分布")
    ax.set_xlabel("年齡層")
    ax.set_ylabel("顧客數")
    ax.tick_params(axis="x", rotation=0)
    st.pyplot(fig)
    plt.close(fig)

# ==================== Tab 2: 會員與分層消費 ====================
with tab2:
    st.subheader("會員 vs. 非會員消費表現")
    member_ratio = df_merged.groupby("member_type").agg(
        交易筆數=("line_item_id", "count"),
        總銷售金額=("line_item_amount", "sum"),
        平均明細金額=("line_item_amount", "mean"),
    )
    member_ratio["筆數佔比(%)"] = (member_ratio["交易筆數"] / member_ratio["交易筆數"].sum() * 100).round(2)
    member_ratio["金額佔比(%)"] = (member_ratio["總銷售金額"] / member_ratio["總銷售金額"].sum() * 100).round(2)
    member_ratio[["總銷售金額", "平均明細金額"]] = member_ratio[["總銷售金額", "平均明細金額"]].round(2)
    st.dataframe(member_ratio[["交易筆數", "筆數佔比(%)", "總銷售金額", "金額佔比(%)", "平均明細金額"]], use_container_width=True)

    st.subheader("主力門市（3, 5, 8）× 年齡層 總消費金額")
    df_mem = df_merged[df_merged["age_group"].notnull()].copy()
    df_top_store = df_mem[df_mem["home_store"].isin(["3", "5", "8"])].copy()
    pivot_store_age = pd.pivot_table(
        df_top_store,
        values="line_item_amount",
        index="age_group",
        columns="home_store",
        aggfunc="sum",
        fill_value=0,
        observed=False,
    ).round(2)

    fig, ax = plt.subplots(figsize=(9, 4))
    pivot_store_age.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title("主力門市（3, 5, 8）各年齡層總消費金額分布")
    ax.set_xlabel("年齡層（10年區隔）")
    ax.set_ylabel("總消費金額")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="常去門市")
    st.pyplot(fig)
    plt.close(fig)

# ==================== Tab 3: 門市規模與坪效 ====================
with tab3:
    st.subheader("各營業門市規模、商圈與訂單營收表現")
    store_tx = df_sales.groupby("sales_outlet_id").agg(
        交易明細數=("line_item_id", "count"),
        訂單數=("transaction_id", "nunique"),
        總銷售數量=("quantity", "sum"),
        總銷售金額=("line_item_amount", "sum"),
    ).reset_index()

    order_totals = df_sales.groupby(["sales_outlet_id", "transaction_id"])["line_item_amount"].sum().reset_index()
    store_avg_order = order_totals.groupby("sales_outlet_id")["line_item_amount"].mean().reset_index().rename(columns={"line_item_amount": "平均每單金額"})

    cust_store_cnt = df_cust.groupby("home_store")["customer_id"].count().reset_index().rename(columns={"home_store": "sales_outlet_id", "customer_id": "常去顧客數"})
    cust_store_cnt["sales_outlet_id"] = cust_store_cnt["sales_outlet_id"].astype(int)

    df_store_perf = (
        df_outlet.merge(store_tx, on="sales_outlet_id", how="left")
        .merge(store_avg_order, on="sales_outlet_id", how="left")
        .merge(cust_store_cnt, on="sales_outlet_id", how="left")
    )
    df_store_active = df_store_perf[df_store_perf["總銷售金額"].notna()].copy()
    df_store_active["每平方英尺營收"] = df_store_active["總銷售金額"] / df_store_active["store_square_feet"]

    cols_show = ["sales_outlet_id", "Neighorhood", "store_square_feet", "常去顧客數", "訂單數", "交易明細數", "總銷售金額", "平均每單金額", "每平方英尺營收"]
    st.dataframe(df_store_active[cols_show].round(2), use_container_width=True, hide_index=True)

    plot_store = df_store_active.sort_values("store_square_feet")
    x_labels = [f"門市 {int(r.sales_outlet_id)} ({int(r.store_square_feet)} sq ft)\n{r.Neighorhood}" for _, r in plot_store.iterrows()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(x_labels, plot_store["總銷售金額"], color="#4C72B0")
    axes[0].set_title("各營業門市面積與總銷售金額")
    axes[0].set_ylabel("總銷售金額")
    axes[1].bar(x_labels, plot_store["每平方英尺營收"], color="#2A9D8F")
    axes[1].set_title("各營業門市「每平方英尺營收」")
    axes[1].set_ylabel("每平方英尺營收")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ==================== Tab 4: 品類與熱銷 TOP 10 ====================
with tab4:
    st.subheader("品類結構摘要")
    total_rev = df_merged["line_item_amount"].sum()
    total_qty = df_merged["quantity"].sum()

    cat_summary = df_merged.groupby("product_category", dropna=False).agg(
        明細筆數=("line_item_id", "count"),
        訂單數=("transaction_id", "nunique"),
        總銷量=("quantity", "sum"),
        總營收=("line_item_amount", "sum"),
    ).sort_values("總營收", ascending=False)
    cat_summary["營收佔比(%)"] = (cat_summary["總營收"] / total_rev * 100).round(2)
    cat_summary["銷量佔比(%)"] = (cat_summary["總銷量"] / total_qty * 100).round(2)
    cat_summary["總營收"] = cat_summary["總營收"].round(2)
    st.dataframe(cat_summary, use_container_width=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    cat_summary["營收佔比(%)"].sort_values().plot(kind="barh", ax=axes[0], color="#2A9D8F")
    axes[0].set_title("各品類營收佔比（%）")
    cat_summary["銷量佔比(%)"].sort_values().plot(kind="barh", ax=axes[1], color="#4C72B0")
    axes[1].set_title("各品類銷量佔比（%）")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("單品熱銷排行榜 TOP 10")
    item_perf = df_merged.groupby(["product_category", "product"], dropna=False).agg(
        總營收=("line_item_amount", "sum"),
        總銷量=("quantity", "sum"),
        訂單數=("transaction_id", "nunique"),
    ).reset_index()
    item_perf["總營收"] = item_perf["總營收"].round(2)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**🏆 營收冠軍 TOP 10**")
        st.dataframe(item_perf.sort_values("總營收", ascending=False).head(10), use_container_width=True, hide_index=True)
    with c2:
        st.markdown("**🔥 銷量冠軍 TOP 10**")
        st.dataframe(item_perf.sort_values("總銷量", ascending=False).head(10), use_container_width=True, hide_index=True)

# ==================== Tab 5: 購物籃與杯型偏好 ====================
with tab5:
    st.subheader("整單購物籃品類關聯組合（Top 15）")
    tx_cats = df_merged.groupby("transaction_id")["product_category"].apply(lambda s: sorted(set(s.dropna())))
    total_tx_count = len(tx_cats)
    multi_tx_cats = tx_cats[tx_cats.str.len() >= 2]

    pair_counts = {}
    for cats_in_tx in multi_tx_cats:
        for c1, c2 in combinations(cats_in_tx, 2):
            pair_counts[(c1, c2)] = pair_counts.get((c1, c2), 0) + 1

    cat_tx_freq = {c: int((tx_cats.apply(lambda s: c in s)).sum()) for c in sorted(df_merged["product_category"].dropna().unique())}
    basket_rows = []
    for (c1, c2), co_cnt in pair_counts.items():
        sup = co_cnt / total_tx_count
        lift = sup / ((cat_tx_freq[c1] / total_tx_count) * (cat_tx_freq[c2] / total_tx_count))
        basket_rows.append({
            "品類A": c1, "品類B": c2, "共同出現訂單數": co_cnt,
            "整單支持度(%)": round(sup * 100, 2),
            "A→B 購買機率(%)": round(co_cnt / cat_tx_freq[c1] * 100, 2),
            "B→A 購買機率(%)": round(co_cnt / cat_tx_freq[c2] * 100, 2),
            "提升度 (Lift)": round(lift, 2),
        })
    df_basket = pd.DataFrame(basket_rows).sort_values("共同出現訂單數", ascending=False).head(15)
    st.dataframe(df_basket, use_container_width=True, hide_index=True)

# ==================== Tab 6: 時段營運節奏 ====================
with tab6:
    st.subheader("各小時營運節奏")
    hourly_pace = df_merged.dropna(subset=["hour"]).groupby("hour").agg(
        訂單數=("transaction_id", "nunique"),
        銷量=("quantity", "sum"),
        營收=("line_item_amount", "sum"),
    )
    hourly_pace["營收佔比(%)"] = (hourly_pace["營收"] / total_rev * 100).round(2)
    hourly_pace["平均每單金額"] = (hourly_pace["營收"] / hourly_pace["訂單數"]).round(2)
    hourly_pace["營收"] = hourly_pace["營收"].round(2)

    fig, ax = plt.subplots(figsize=(10, 4))
    hourly_pace["營收"].plot(kind="bar", ax=ax, color="#E76F51")
    ax.set_title("各小時營收節奏")
    ax.set_xlabel("小時 (Hour)")
    ax.set_ylabel("總營收")
    ax.tick_params(axis="x", rotation=0)
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(hourly_pace, use_container_width=True)