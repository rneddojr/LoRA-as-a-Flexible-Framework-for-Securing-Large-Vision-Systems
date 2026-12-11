"""
Script Name : check_metadata.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Counts the metadata entries under one folder, by source and class.

Usage:
    python Datasets/check_metadata.py --metadata_file <metadata.csv> --target_folder <folder>
"""

import pandas as pd
import os
import argparse
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(
        description='Count metadata entries by source and unified class for a specific folder.')
    parser.add_argument('--metadata_file', required=True, help='Path to the metadata CSV file')
    parser.add_argument('--target_folder', required=True, help='Target folder path to filter images')
    args = parser.parse_args()

    metadata_file = os.path.abspath(args.metadata_file)
    target_folder = os.path.normpath(os.path.abspath(args.target_folder))

    try:
        df = pd.read_csv(metadata_file)
        print(f"✅ Successfully loaded metadata file with {len(df):,} entries")

        metadata_dir = os.path.dirname(metadata_file)

        if "test" in args.target_folder:
            df['abs_image_path'] = df['image_path'].apply(
                lambda x: os.path.join(metadata_dir, x.replace("test/", "", 1)))
        elif "val" in args.target_folder:
            df['abs_image_path'] = df['image_path'].apply(
                lambda x: os.path.join(metadata_dir, x.replace("val/", "", 1)))
        elif "train" in args.target_folder:
            df['abs_image_path'] = df['image_path'].apply(
                lambda x: os.path.join(metadata_dir, x.replace("train/", "", 1)))

        print("\nFiltering images in target folder...")
        filtered_paths = []
        for path in tqdm(df['abs_image_path'], desc="Processing images"):
            if os.path.normpath(os.path.dirname(path)) == target_folder:
                if os.path.exists(path):
                    filtered_paths.append(True)
                    continue
            filtered_paths.append(False)

        filtered_df = df[filtered_paths]

        source_counts = filtered_df['source'].value_counts().reset_index()
        source_counts.columns = ['Source', 'Count']

        class_counts = filtered_df['unified_class'].value_counts().reset_index()
        class_counts.columns = ['Unified Class', 'Count']

        print(f"\nFound {len(filtered_df):,} matching entries in target folder")

        print("\nCount by Source:")
        print(source_counts.to_string(index=False))

        print("\nCount by Unified Class:")
        print(class_counts.to_string(index=False))

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()