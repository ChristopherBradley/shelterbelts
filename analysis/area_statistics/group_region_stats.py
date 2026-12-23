#!/usr/bin/env python
"""
This file summarises the sizes of the tree groups in each region, from the centrelines created by the pipeline.

A group belongs to the region containing the midpoint of its centreline.

Usage:
    python group_region_stats.py indices_default_windmethod/*_centrelines.gpkg \
        --output_csv groups/2025_default_windmethod.csv
"""

import argparse

import geopandas as gpd
import numpy as np
import pandas as pd

from area_utils import REGION_SETS, load_nlum, load_regions, mercator_to_lonlat, nlum_index

# Number of decimal places
SIZES = {'area_ha': 4, 'centreline_length_m': 2, 'skeleton_width_m': 2, 'ellipse_length_m': 2, 'ellipse_width_m': 2,
         'perimeter_m': 2}


def load_groups(gpkg):
    """Midpoint and size on the ground of each tree group. The gpkg sizes are in 10 m pixels"""
    lines = gpd.read_file(gpkg)
    midpoint = lines.geometry.interpolate(0.5, normalized=True)
    _, lat = mercator_to_lonlat(midpoint.x, midpoint.y)
    scale = np.cos(np.radians(lat))
    return gpd.GeoDataFrame({
        'category': lines['category_id'].astype(int),
        'area_ha': lines['area'] * 100 / 10000 * scale**2,
        'centreline_length_m': lines.length * scale,
        'skeleton_width_m': lines['skeleton_width'] * 10 * scale,
        'ellipse_length_m': lines['ellipse_length'] * 10 * scale,
        'ellipse_width_m': lines['ellipse_width'] * 10 * scale,
        'perimeter_m': lines['perimeter'] * 10 * scale,
    }, geometry=midpoint)


def summarise(groups, region_set):
    """Number of groups and statistics of each size, for each region and category"""
    by = groups.groupby([region_set, 'category'])
    table = by.size().rename('n_groups').to_frame()
    for size, decimals in SIZES.items():
        stats = pd.DataFrame({
            'sum': by[size].sum(), 'mean': by[size].mean(), 'sd': by[size].std(), 'min': by[size].min(),
            'q25': by[size].quantile(0.25), 'median': by[size].median(), 'q75': by[size].quantile(0.75), 'max': by[size].max(),
        })
        table = table.join(stats.add_prefix(f'{size}_').round(decimals))
    return table.rename_axis(['region_name', 'category']).reset_index()


def group_region_stats(gpkgs):
    """Statistics of the tree groups, for each extent, region and category"""
    groups = pd.concat([load_groups(gpkg) for gpkg in gpkgs], ignore_index=True)
    nlum = load_nlum()
    on_nlum = nlum[0][nlum_index(nlum, groups.geometry.x.values, groups.geometry.y.values)]
    for region_set in REGION_SETS:
        regions = load_regions(region_set)[['region_name', 'geometry']]
        matches = groups[['geometry']].sjoin(regions, predicate='within')['region_name']
        groups[region_set] = matches[~matches.index.duplicated()].reindex(groups.index).fillna('outside').astype('category')
    groups['national'] = 'Australia'
    groups = pd.DataFrame(groups.drop(columns='geometry'))

    tables = []
    for extent, mask in {'4km_tiles': slice(None), '250m_nlum': on_nlum}.items():
        subset = groups[mask]
        core_and_edge = subset[subset['category'].isin([12, 13])].assign(category='12+13')
        for region_set in [*REGION_SETS, 'national']:
            for rows in [subset, core_and_edge, subset.assign(category='all')]:
                tables.append(summarise(rows, region_set).assign(extent=extent, region_set=region_set))
    return pd.concat(tables)


def parse_arguments():
    parser = argparse.ArgumentParser(description='Summarise the sizes of the tree groups in each region')
    parser.add_argument('gpkgs', nargs='+', help='Centrelines from the pipeline, in EPSG:3857')
    parser.add_argument('--output_csv', required=True)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_arguments()
    group_region_stats(args.gpkgs).to_csv(args.output_csv, index=False)
    print(f'Saved: {args.output_csv}')
