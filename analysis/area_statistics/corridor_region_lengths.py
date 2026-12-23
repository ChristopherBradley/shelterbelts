#!/usr/bin/env python
"""
This file calculates the length of hydrolines and roads in each region, based on what's within 10 m of the line.

Usage:
    python corridor_region_lengths.py indices_default_windmethod_masked/*_merged_shelter_categories.tif \
        --opportunities_dir indices_more_windmethod_masked --output_csv lengths/2025_default_windmethod.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from area_utils import LINES, REGION_SETS, burn, disk, load_nlum, load_regions, nlum_index, region_names, sample_lines


def within_10m(mask, samples, include_centre=True):
    """Whether the pixel of each sample or its four neighbours are in the mask"""
    result = np.zeros(len(samples), dtype=bool)
    for dy, dx in disk(1):
        if include_centre or (dy, dx) != (0, 0):
            row = np.clip(samples['row'] + dy, 0, mask.shape[0] - 1)
            col = np.clip(samples['col'] + dx, 0, mask.shape[1] - 1)
            result |= mask[row, col]
    return result


def classify_lines(categories_tif, opportunities_tif):
    """Samples along the hydrolines and roads in one tif, with the class of each sample"""
    with rasterio.open(categories_tif) as src:
        categories, transform = src.read(1), src.transform
    with rasterio.open(opportunities_tif) as src:
        plantable = np.isin(src.read(1), [15, 17])

    lines = []
    for feature, (_, _, tree_category) in LINES.items():
        samples = sample_lines(feature, transform, categories.shape)
        samples = samples[categories[samples['row'], samples['col']] != 255]
        has_trees = within_10m(categories == tree_category, samples)
        has_space = within_10m(plantable, samples, include_centre=False)
        samples['class'] = pd.Categorical.from_codes(np.select([has_trees, has_space], [0, 1], 2),
                                                     ['existing tree cover', 'grassland or cropland', 'other'])
        lines.append(samples.assign(feature=feature))
    return pd.concat(lines), transform, categories.shape


def corridor_region_lengths(categories_tifs, opportunities_dir):
    """Kilometres of hydroline and road, for each extent, region and class"""
    region_sets = {name: load_regions(name) for name in REGION_SETS}
    nlum = load_nlum()
    tables = []
    for tif in categories_tifs:
        opportunities_tif = Path(opportunities_dir) / Path(tif).name.replace('shelter_categories', 'opportunities')
        samples, transform, shape = classify_lines(tif, opportunities_tif)
        on_nlum = nlum[0][nlum_index(nlum, samples['x'].values, samples['y'].values)]
        for region_set, regions in region_sets.items():
            region_id = burn(regions, regions['region_id'].values, transform, shape)
            samples['region_name'] = region_names(regions)[region_id[samples['row'], samples['col']]]
            for extent, subset in {'4km_tiles': samples, '250m_nlum': samples[on_nlum]}.items():
                length = subset.groupby(['region_name', 'feature', 'class'], observed=True)['length_km'].sum().reset_index()
                tables.append(length.assign(extent=extent, region_set=region_set))
        print(f'Measured: {tif}', flush=True)
    return pd.concat(tables).groupby(['extent', 'region_set', 'region_name', 'feature', 'class'], observed=True).sum().reset_index()


def parse_arguments():
    parser = argparse.ArgumentParser(description='Calculate the length of hydrolines and roads in each region')
    parser.add_argument('tifs', nargs='+', help='Shelter categories from the default configuration')
    parser.add_argument('--opportunities_dir', required=True, help='Opportunities from the more shelterbelts configuration')
    parser.add_argument('--output_csv', required=True)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_arguments()
    corridor_region_lengths(args.tifs, args.opportunities_dir).to_csv(args.output_csv, index=False)
    print(f'Saved: {args.output_csv}')
