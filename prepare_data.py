"""下載 seaborn 內建 Titanic 資料集，清理欄位後輸出 CSV。"""

from pathlib import Path

import pandas as pd
import seaborn as sns


ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT_DIR / "data" / "titanic_cleaned.csv"


def main() -> None:
    # seaborn 首次載入時會從 seaborn-data 取得內建資料集。
    titanic = sns.load_dataset("titanic")

    # 保留預測時可由乘客資料提供的欄位，避免使用姓名、船票等高基數欄位。
    columns = ["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    data = titanic.loc[:, columns].copy()

    # 目標欄位不可缺漏；其餘缺值以中位數或眾數補齊，與模型輸入欄位一致。
    data = data.dropna(subset=["survived"])
    data["age"] = data["age"].fillna(data["age"].median())
    data["fare"] = data["fare"].fillna(data["fare"].median())
    data["embarked"] = data["embarked"].fillna(data["embarked"].mode().iloc[0])

    # 類別欄位轉成一致的小寫文字，目標欄位轉成整數 0/1。
    data["sex"] = data["sex"].astype(str).str.lower()
    data["embarked"] = data["embarked"].astype(str).str.upper()
    data["survived"] = data["survived"].astype(int)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"已清理 {len(data)} 筆資料，輸出至：{OUTPUT_PATH}")


if __name__ == "__main__":
    main()
