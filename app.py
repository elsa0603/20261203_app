"""鐵達尼號生存預測 Streamlit 網頁。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "titanic_cleaned.csv"
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
NUMERIC_FEATURES = ["pclass", "age", "sibsp", "parch", "fare"]
CATEGORICAL_FEATURES = ["sex", "embarked"]


@st.cache_resource
def load_model_and_score() -> tuple[Pipeline, float]:
    """讀取清理後 CSV，評估並以全部資料訓練隨機森林模型。"""
    data = pd.read_csv(DATA_PATH)
    x = data[FEATURES]
    y = data["survived"]

    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocess", preprocess),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    # 以保留測試資料的方式顯示參考準確率，再使用完整資料訓練預測模型。
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(x_train, y_train)
    validation_accuracy = accuracy_score(y_test, model.predict(x_test))
    model.fit(x, y)
    return model, validation_accuracy


st.set_page_config(page_title="鐵達尼號生存預測", page_icon="🚢", layout="centered")
st.title("🚢 鐵達尼號生存預測")
st.markdown(
    "輸入乘客基本資料，看看隨機森林模型如何預測其生還機率。"
    "本示範使用 seaborn Titanic 資料集訓練，結果僅供學習參考。"
)

if not DATA_PATH.exists():
    st.error("找不到清理後的資料 CSV。請先在專案資料夾執行：`python prepare_data.py`")
    st.stop()

try:
    model, validation_accuracy = load_model_and_score()
except Exception as error:
    st.error(f"載入資料或訓練模型時發生錯誤：{error}")
    st.stop()

st.caption(f"模型留出資料準確率：{validation_accuracy:.1%}（僅供參考）")
st.subheader("乘客資料")

with st.form("passenger_form"):
    col1, col2 = st.columns(2)
    with col1:
        pclass_label = st.selectbox("船艙等級", ["頭等艙", "二等艙", "三等艙"], index=2)
        sex_label = st.selectbox("性別", ["女性", "男性"])
        age = st.slider("年齡", min_value=0, max_value=80, value=30)
        fare = st.number_input("票價（英鎊）", min_value=0.0, max_value=600.0, value=32.2, step=1.0)
    with col2:
        sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
        embarked_label = st.selectbox(
            "登船港口",
            ["南安普敦（S）", "瑟堡（C）", "皇后鎮（Q）"],
            help="資料集中的代碼：S 南安普敦、C 瑟堡、Q 皇后鎮。",
        )
    submitted = st.form_submit_button("預測生還機率", type="primary", use_container_width=True)

if submitted:
    pclass = {"頭等艙": 1, "二等艙": 2, "三等艙": 3}[pclass_label]
    sex = "female" if sex_label == "女性" else "male"
    embarked = {"南安普敦（S）": "S", "瑟堡（C）": "C", "皇后鎮（Q）": "Q"}[embarked_label]
    passenger = pd.DataFrame(
        [{"pclass": pclass, "sex": sex, "age": age, "sibsp": sibsp,
          "parch": parch, "fare": fare, "embarked": embarked}],
        columns=FEATURES,
    )
    probability = model.predict_proba(passenger)[0]
    survival_probability = float(probability[list(model.classes_).index(1)])
    prediction = int(survival_probability >= 0.5)

    st.divider()
    st.subheader("預測結果")
    if prediction:
        st.success("模型預測：較可能生還")
    else:
        st.warning("模型預測：較可能未能生還")
    st.metric("預測生還機率", f"{survival_probability:.1%}")
    st.progress(survival_probability, text="生還機率")

st.markdown(
    "---\n**欄位說明：** `sibsp` 為同行兄弟姊妹或配偶人數，`parch` 為同行父母或子女人數。"
    "模型僅根據資料集中的統計關係預測，不能代表個人真實結果。"
)
