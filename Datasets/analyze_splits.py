"""
Script Name : analyze_splits.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Prints the class counts of each split of a sign-crop dataset.

Usage:
    python Datasets/analyze_splits.py --input_dir ./Datasets/Mapillary_Signs_fine
"""

import pandas as pd
from pathlib import Path
import argparse


def analyze_splits(input_dir):
    input_path = Path(input_dir)
    splits = ['train', 'val', 'test']

    found_splits = []
    for split in splits:
        metadata_file = input_path / split / 'metadata.csv'
        if metadata_file.exists():
            found_splits.append(split)

    if not found_splits:
        print(f"No metadata.csv files found in {input_dir}")
        return

    print("=" * 60)
    print("SPLIT ANALYSIS: IMAGES PER CLASS")
    print("=" * 60)

    all_data = {}
    total_summary = {}

    for split in found_splits:
        metadata_file = input_path / split / 'metadata.csv'
        try:
            df = pd.read_csv(metadata_file)
            all_data[split] = df

            class_counts = df['unified_class'].value_counts().sort_index()
            total_summary[split] = {
                'total': len(df),
                'class_counts': class_counts,
                'num_classes': len(class_counts)
            }

        except Exception as e:
            print(f"Error reading {metadata_file}: {e}")
            continue

    for split in found_splits:
        if split not in all_data:
            continue

        df = all_data[split]
        class_counts = total_summary[split]['class_counts']
        total_images = total_summary[split]['total']

        print(f"\n{split.upper()} SPLIT")
        print("-" * 40)
        print(f"Total images: {total_images}")
        print(f"Number of classes: {len(class_counts)}")
        print("\nClass distribution:")
        print("-" * 25)

        max_class_len = max(len(str(cls)) for cls in class_counts.index)
        for class_name, count in class_counts.items():
            percentage = (count / total_images) * 100
            print(f"  {class_name:<{max_class_len}} : {count:>4} ({percentage:>5.1f}%)")

    print("\n" + "=" * 60)
    print("SUMMARY ACROSS ALL SPLITS")
    print("=" * 60)

    all_classes = set()
    for split in found_splits:
        if split in all_data:
            all_classes.update(all_data[split]['unified_class'].unique())

    all_classes = sorted(list(all_classes))

    header = f"{'Class':<20} " + "".join(f"{split.upper():>10} " for split in found_splits) + f"{'TOTAL':>10}"
    print(header)
    print("-" * len(header))

    class_totals = {cls: 0 for cls in all_classes}
    split_totals = {split: 0 for split in found_splits}

    for class_name in all_classes:
        row = f"{class_name:<20}"
        class_total = 0

        for split in found_splits:
            if split in all_data:
                count = len(all_data[split][all_data[split]['unified_class'] == class_name])
                row += f"{count:>10} "
                class_total += count
                split_totals[split] += count
            else:
                row += f"{'N/A':>10} "

        row += f"{class_total:>10}"
        print(row)
        class_totals[class_name] = class_total

    print("-" * len(header))
    total_row = f"{'TOTAL':<20}"
    grand_total = 0

    for split in found_splits:
        if split in total_summary:
            total_row += f"{total_summary[split]['total']:>10} "
            grand_total += total_summary[split]['total']
        else:
            total_row += f"{'N/A':>10} "

    total_row += f"{grand_total:>10}"
    print(total_row)

    print("\n" + "=" * 60)
    print("SOURCE DISTRIBUTION")
    print("=" * 60)

    for split in found_splits:
        if split in all_data:
            df = all_data[split]
            source_counts = df['source'].value_counts()
            total = len(df)

            print(f"\n{split.upper()}:")
            max_source_len = max(len(str(source)) for source in source_counts.index)
            for source, count in source_counts.items():
                percentage = (count / total) * 100
                print(f"  {source:<{max_source_len}} : {count:>4} ({percentage:>5.1f}%)")


def main():
    parser = argparse.ArgumentParser(description='Analyze split distribution - images per class per split')
    parser.add_argument('--input_dir', default='./Datasets/Mapillary_Signs_fine', help='Input directory containing the split data')

    args = parser.parse_args()

    analyze_splits(args.input_dir)


if __name__ == "__main__":
    main()