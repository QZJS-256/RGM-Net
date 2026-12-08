#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
HiESD 数据集统计程序

实际目录结构：

HiESD_S82_R42/
├─ Train/
│  ├─ carcinoma/
│  │  ├─ WSI_name_1/
│  │  ├─ WSI_name_2/
│  │  └─ ...
│  └─ non_carcinoma/
│     ├─ WSI_name_3/
│     └─ ...
└─ Test/
   ├─ carcinoma/
   │  ├─ WSI_name_4/
   │  └─ ...
   └─ non_carcinoma/
      ├─ WSI_name_5/
      └─ ...

注意：
- carcinoma / non_carcinoma 下面的“一级子目录名”就是 WSI_name。
- 本程序只统计这些一级子目录。
- 不进入 WSI_name 子目录。
- 不统计子目录中的图片、patch 或其他文件。

Excel 表结构严格为：

SAMPLE_NUM | WSI_name | Class | 数据划分

使用方法：

    pip install openpyxl

    python hiesd_wsi_inventory.py --root "D:/dataset/HiESD_S82_R42"

指定输出 Excel：

    python hiesd_wsi_inventory.py \
        --root "D:/dataset/HiESD_S82_R42" \
        --output "D:/result/HiESD_WSI清单.xlsx"
"""

import argparse
from pathlib import Path
from collections import Counter, defaultdict

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.table import Table, TableStyleInfo


# 统计顺序
SPLIT_ORDER = ["Train", "Test"]
CLASS_ORDER = ["carcinoma", "non_carcinoma"]


def collect_wsi_records(root: Path):
    """
    只读取：
        root/Train/carcinoma/*/
        root/Train/non_carcinoma/*/
        root/Test/carcinoma/*/
        root/Test/non_carcinoma/*/

    每一个一级子目录的目录名直接作为 WSI_name。
    不递归扫描 WSI 子目录内部。
    """
    records = []
    sample_num = 0

    for split in SPLIT_ORDER:
        for class_name in CLASS_ORDER:
            class_dir = root / split / class_name

            if not class_dir.exists():
                print(f"[警告] 目录不存在：{class_dir}")
                continue

            if not class_dir.is_dir():
                print(f"[警告] 不是目录：{class_dir}")
                continue

            # 关键：只取一级子目录，不进入里面
            wsi_dirs = sorted(
                [
                    p for p in class_dir.iterdir()
                    if p.is_dir() and not p.name.startswith(".")
                ],
                key=lambda p: p.name.lower()
            )

            for wsi_dir in wsi_dirs:
                records.append({
                    "SAMPLE_NUM": sample_num,
                    "WSI_name": wsi_dir.name,
                    "Class": class_name,
                    "数据划分": split,
                })
                sample_num += 1

    return records


def save_excel(records, output_path: Path):
    """
    Excel 只保留用户要求的 4 列：
    SAMPLE_NUM | WSI_name | Class | 数据划分
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "WSI清单"

    headers = ["SAMPLE_NUM", "WSI_name", "Class", "数据划分"]
    ws.append(headers)

    for r in records:
        ws.append([
            r["SAMPLE_NUM"],
            r["WSI_name"],
            r["Class"],
            r["数据划分"],
        ])

    # 表头格式
    header_fill = PatternFill("solid", fgColor="D9E2F3")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(
            horizontal="center",
            vertical="center"
        )

    # 数据格式
    for row in ws.iter_rows(min_row=2):
        row[0].alignment = Alignment(horizontal="right")
        row[1].alignment = Alignment(horizontal="left")
        row[2].alignment = Alignment(horizontal="left")
        row[3].alignment = Alignment(horizontal="left")

    # 列宽
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 42
    ws.column_dimensions["C"].width = 20
    ws.column_dimensions["D"].width = 14

    ws.freeze_panes = "A2"

    # Excel 表格样式
    if records:
        table = Table(
            displayName="HiESD_WSI_Table",
            ref=f"A1:D{len(records) + 1}"
        )
        table.tableStyleInfo = TableStyleInfo(
            name="TableStyleMedium2",
            showFirstColumn=False,
            showLastColumn=False,
            showRowStripes=True,
            showColumnStripes=False
        )
        ws.add_table(table)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)


def print_statistics(records):
    """终端输出统计结果。"""

    total = len(records)

    split_count = Counter(r["数据划分"] for r in records)
    class_count = Counter(r["Class"] for r in records)
    cross_count = Counter(
        (r["数据划分"], r["Class"])
        for r in records
    )

    print("\n" + "=" * 55)
    print("HiESD WSI 数据统计")
    print("=" * 55)

    print(f"WSI 总数：{total}")

    print("\n[按数据划分]")
    for split in SPLIT_ORDER:
        n = split_count.get(split, 0)
        ratio = n / total * 100 if total else 0
        print(f"{split:>5}: {n:4d}  ({ratio:.2f}%)")

    print("\n[按类别]")
    for class_name in CLASS_ORDER:
        n = class_count.get(class_name, 0)
        ratio = n / total * 100 if total else 0
        print(f"{class_name:>15}: {n:4d}  ({ratio:.2f}%)")

    print("\n[数据划分 × 类别]")
    for split in SPLIT_ORDER:
        for class_name in CLASS_ORDER:
            n = cross_count.get((split, class_name), 0)
            print(f"{split:>5} / {class_name:<15}: {n}")

    # 检查相同 WSI_name 是否出现在多个位置
    locations = defaultdict(list)

    for r in records:
        locations[r["WSI_name"]].append(
            (r["数据划分"], r["Class"])
        )

    duplicates = {
        name: locs
        for name, locs in locations.items()
        if len(locs) > 1
    }

    print("\n[重复 WSI_name 检查]")
    if not duplicates:
        print("未发现重复 WSI_name。")
    else:
        print(
            f"发现 {len(duplicates)} 个重复 WSI_name，"
            "请重点检查 Train/Test 数据泄漏："
        )
        for name, locs in duplicates.items():
            print(f"  {name} -> {locs}")

    print("=" * 55)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "统计 HiESD 数据集中 carcinoma/non_carcinoma "
            "目录下的一级 WSI 子目录，并生成 Excel 清单。"
        )
    )

    parser.add_argument(
        "--root",
        required=True,
        help="HiESD_S82_R42 根目录"
    )

    parser.add_argument(
        "--output",
        default="",
        help="输出 Excel 路径；不指定时保存在数据集根目录"
    )

    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(
            f"数据集根目录不存在：{root}"
        )

    if not root.is_dir():
        raise NotADirectoryError(
            f"指定路径不是目录：{root}"
        )

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    else:
        output_path = root / f"{root.name}_WSI统计清单.xlsx"

    records = collect_wsi_records(root)

    if not records:
        print(
            "\n[警告] 没有发现任何 WSI 子目录。\n"
            "请确认目录结构类似：\n"
            "HiESD_S82_R42/Train/carcinoma/<WSI_name>/\n"
            "HiESD_S82_R42/Train/non_carcinoma/<WSI_name>/\n"
            "HiESD_S82_R42/Test/carcinoma/<WSI_name>/\n"
            "HiESD_S82_R42/Test/non_carcinoma/<WSI_name>/"
        )

    save_excel(records, output_path)
    print_statistics(records)

    print(f"\nExcel 已生成：{output_path}")


if __name__ == "__main__":
    main()
