import pandas as pd
import argparse
import json

def convert_xlsx_to_json(input_path, output_path):
    """
    将XLSX文件转换为JSON Lines格式。

    Args:
        input_path (str): 输入的XLSX文件路径。
        output_path (str): 输出的JSON文件路径。
    """
    try:
        print(f"正在读取文件: {input_path}")
        # 需要 openpyxl 引擎来读取 .xlsx 文件
        df = pd.read_excel(input_path, engine='openpyxl')
        print("文件读取成功。")

        # 检查并重命名列
        column_mapping = {
            '工单描述': 'description',
            '一级分类': 'level1',
            '二级分类': 'level2',
            '三级分类': 'level3'
        }

        # 只重命名存在的列
        df_renamed = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})

        # 确保目标列存在
        required_cols = ['description', 'level1', 'level2', 'level3']

        # 如果列名不匹配，尝试按顺序分配
        if not all(col in df_renamed.columns for col in required_cols):
            print("警告: 文件中的列名与预期不完全匹配。")
            print(f"预期的列: {required_cols}")
            print(f"文件中的列: {df.columns.tolist()}")
            if len(df.columns) >= 4:
                print("将按顺序分配前四列作为 description, level1, level2, level3。")
                df_renamed = df.copy()
                df_renamed.columns = required_cols + df.columns[4:].tolist()
            else:
                print(f"错误: 文件至少需要4列，但只有 {len(df.columns)} 列。")
                return

        print(f"正在将数据写入: {output_path}")
        with open(output_path, 'w', encoding='utf-8') as f:
            # 使用 to_dict('records') 更高效
            records = df_renamed[required_cols].to_dict('records')
            for record in records:
                # 将NaN或None转换为空字符串
                for key, value in record.items():
                    if pd.isna(value):
                        record[key] = ""

                f.write(json.dumps(record, ensure_ascii=False) + '\n')

        print(f"转换完成！共处理 {len(records)} 条记录。")

    except FileNotFoundError:
        print(f"错误: 输入文件未找到 '{input_path}'")
    except ImportError:
        print("错误: 缺少 'openpyxl' 库。请先安装它来处理 .xlsx 文件。")
        print("安装命令: pip install openpyxl")
    except Exception as e:
        print(f"发生错误: {e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='将XLSX数据文件转换为JSON Lines格式。')
    parser.add_argument('input_file', type=str, help='输入的XLSX文件路径。')
    parser.add_argument('output_file', type=str, help='输出的JSON文件路径。')

    args = parser.parse_args()

    convert_xlsx_to_json(args.input_file, args.output_file)
