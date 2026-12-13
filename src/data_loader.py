import pandas as pd
import ftfy

def load_raw_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin1")

    # Repair mojibake (e.g., Bras�_lia -> Brasília)
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].apply(lambda x: ftfy.fix_text(x) if isinstance(x, str) else x)

    return df