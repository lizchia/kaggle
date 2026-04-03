import pandas as pd
import sys

def convert_csv(input_file, output_file):
    # 1. 讀取原始檔案
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        print(f"錯誤：找不到檔案 {input_file}")
        return

    # 2. 定義類別映射字典
    mapping = {
        'neoplasms': 1,
        'digestive system diseases': 2,
        'nervous system diseases': 3,
        'cardiovascular diseases': 4,
        'general pathological conditions': 5
    }

    # 3. 處理欄位名稱 (將 id 改為 index)
    if 'id' in df.columns:
        df.rename(columns={'id': 'index'}, inplace=True)
    
    # 4. 轉換 label 欄位的值
    # 使用 map 進行替換，若找不到對應的值會變成 NaN
    df['label'] = df['label'].map(mapping)

    # 檢查是否有無法轉換的標籤
    if df['label'].isnull().any():
        print("警告：部分標籤無法識別，請檢查原始檔案中的名稱是否正確。")

    # 5. 儲存結果
    df.to_csv(output_file, index=False)
    print(f"轉換完成！已儲存至：{output_file}")
    print(df.head()) # 顯示前幾行確認

if __name__ == "__main__":
    # 預設檔名
    default_input = 'plm_biobert_20260331_134700.csv'
    default_output = 'submission_plm_biobert_20260331_134700.csv'

    # 如果執行時有給參數，就用參數；否則用預設值
    # 例如執行：python convert.py my_data.csv result.csv
    input_file = sys.argv[1] if len(sys.argv) > 1 else default_input
    output_file = sys.argv[2] if len(sys.argv) > 2 else default_output

    convert_csv(input_file, output_file)