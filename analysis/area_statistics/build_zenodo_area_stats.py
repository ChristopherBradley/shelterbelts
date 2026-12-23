#!/usr/bin/env python
"""
This file combines the outputs of the other scripts in this folder into the csvs of the Zenodo area statistics record.

The input folder should contain these files, with both layers in 2025 and just the shelter categories in other years:
    areas/<year>_<config>_<layer>.csv    tif_area_counts.py on the shelter categories and opportunities
    areas/2025_distance.csv              tif_area_counts.py on the tifs from corridor_opportunities.py
    lengths/*.csv                        corridor_region_lengths.py
    groups/2025_<config>.csv             group_region_stats.py

The README.md, data_dictionary.csv and category_codes.csv in the record are written by hand.

Usage:
    python build_zenodo_area_stats.py --input_dir stats --record_dir zenodo_record
"""

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd

from area_utils import REGION_SETS

YEARS = range(2017, 2027)
WIND_CONFIGS = ['less_windmethod', 'default_windmethod', 'more_windmethod']

REGION_SOURCES = {
    'state': 'ABS ASGS Edition 3, States and Territories 2021 (STE_2021_AUST_GDA2020)',
    'ibra': 'IBRA 7 bioregions (DCCEEW)',
    'grdc': 'GRDC agro-ecological zones',
    'lga': 'ABS ASGS Edition 3, Local Government Areas 2025 (LGA_2025_AUST_GDA2020)',
}
RUN = ['product', 'config', 'year', 'extent']
REGION = ['region_set', 'region_code', 'region_name']


def load_region_codes():
    """Name and official code of every region"""
    tables = []
    for region_set, (path, name, code) in REGION_SETS.items():
        gdf = gpd.read_file(path, ignore_geometry=True).dropna(subset=name).drop_duplicates(name)
        table = pd.DataFrame({'region_code': gdf[code], 'region_name': gdf[name]})
        table['state'] = gdf['STE_NAME21'] if region_set == 'lga' else ''
        table['source'] = REGION_SOURCES[region_set]
        table['attribute'] = name if name == code else f'{code}, {name}'
        outside = pd.DataFrame({'region_code': ['outside'], 'region_name': ['outside']})
        tables.append(pd.concat([table, outside]).assign(region_set=region_set))
    return pd.concat(tables)[['region_set', 'region_code', 'region_name', 'state', 'source', 'attribute']]


def check_totals(df, by, values):
    """Every region set should add up to the same total"""
    totals = df.groupby([*by, 'region_set'])[values].sum().unstack('region_set')
    spread = (totals.T.groupby(level=0).max() - totals.T.groupby(level=0).min()).T
    assert totals.notna().all(axis=None) and spread.max(axis=None) < 0.01, f'The region sets have different totals: {spread.max()}'


def add_national(df, by, values):
    """Add the total of the states"""
    national = df[df['region_set'] == 'state'].groupby(by, as_index=False)[values].sum()
    return pd.concat([df, national.assign(region_set='national', region_name='Australia')])


def load_areas(input_dir):
    """Area of each shelter category and opportunity"""
    runs = [(2025, config, layer) for config in [*WIND_CONFIGS, 'default_percentmethod']
            for layer in ['shelter_categories', 'opportunities']]
    runs += [(year, 'default_windmethod', 'shelter_categories') for year in YEARS if year != 2025]
    areas = pd.concat([pd.read_csv(input_dir / 'areas' / f'{year}_{config}_{layer}.csv').assign(year=year, config=config, layer=layer)
                       for year, config, layer in runs])
    by = ['config', 'year', 'extent', 'layer', 'value']
    check_totals(areas, by, ['pixel_count', 'area_ha'])
    return add_national(areas, by, ['pixel_count', 'area_ha'])


def load_opportunity_areas(input_dir):
    """Area within each distance of a hydroline or road, including the shorter distances"""
    areas = pd.read_csv(input_dir / 'areas' / '2025_distance.csv')
    areas = areas[areas['value'].between(1, 10)]
    areas['feature'] = areas['value'].gt(5).map({False: 'hydroline', True: 'road'})
    areas['distance_m'] = (areas['value'] - 1) % 5 * 10 + 10
    index = ['extent', 'region_set', 'region_name', 'feature']
    areas = areas.pivot_table(index=index, columns='distance_m', values=['pixel_count', 'area_ha'], fill_value=0)
    areas = areas.T.groupby(level=0).cumsum().T.stack('distance_m').reset_index()
    areas = areas.loc[areas['pixel_count'] > 0, [*index, 'distance_m', 'pixel_count', 'area_ha']].astype({'pixel_count': int})
    by = ['extent', 'feature', 'distance_m']
    check_totals(areas, by, ['pixel_count', 'area_ha'])
    return add_national(areas, by, ['pixel_count', 'area_ha']).assign(config='default_windmethod', year=2025)


def load_lengths(input_dir):
    """Length of hydrolines and roads"""
    lengths = pd.concat([pd.read_csv(csv) for csv in (input_dir / 'lengths').glob('*.csv')])
    lengths = lengths.groupby(['extent', 'region_set', 'region_name', 'feature', 'class'], as_index=False).sum()
    by = ['extent', 'feature', 'class']
    check_totals(lengths, by, ['length_km'])
    return add_national(lengths, by, ['length_km']).assign(config='default_windmethod', year=2025)


def load_groups(input_dir):
    """Statistics of the tree groups"""
    groups = pd.concat([pd.read_csv(input_dir / 'groups' / f'2025_{config}.csv').assign(config=config) for config in WIND_CONFIGS])
    check_totals(groups, ['config', 'extent', 'category'], ['n_groups'])
    return groups.assign(year=2025)


def build_zenodo_area_stats(input_dir, record_dir):
    """Save the csvs for each region set"""
    input_dir, record_dir = Path(input_dir), Path(record_dir)
    regions = load_region_codes()
    regions.sort_values(['region_set', 'region_code']).to_csv(record_dir / 'regions.csv', index=False)
    national = pd.DataFrame({'region_set': ['national'], 'region_code': ['AUS'], 'region_name': ['Australia']})
    codes = pd.concat([regions[REGION], national])

    def save(df, name, by):
        """by is the columns that identify a row within a region"""
        df = df.assign(product='unet').merge(codes, how='left', validate='many_to_one')
        assert df['region_code'].notna().all(), 'Some region names are not in the boundary files'
        values = [column for column in df.columns if column not in [*RUN, *REGION, *by]]
        df = df.sort_values([*RUN, 'region_code', *[column for column in by if column != 'label']])
        for region_set, table in df.groupby('region_set'):
            filename = record_dir / f'{name}_{region_set}.csv'
            table[[*RUN, *REGION, *by, *values]].to_csv(filename, index=False, float_format='%.10g')
            print(f'Saved: {filename}')

    category_codes = pd.read_csv(record_dir / 'category_codes.csv')
    areas = load_areas(input_dir).merge(category_codes[['layer', 'value', 'label']], how='left')
    save(areas.round({'area_ha': 2}), 'area', ['layer', 'value', 'label'])
    save(load_opportunity_areas(input_dir).round({'area_ha': 2}), 'opportunity_area', ['feature', 'distance_m'])
    save(load_lengths(input_dir).round({'length_km': 3}), 'line_length', ['feature', 'class'])

    labels = category_codes[category_codes['layer'] == 'shelter_categories'].astype({'value': str}).set_index('value')['label']
    labels = {**labels, '12+13': 'Patch Core and Edge', 'all': 'All groups'}
    groups = load_groups(input_dir)
    save(groups.assign(label=groups['category'].map(labels)), 'patch', ['category', 'label'])


def parse_arguments():
    parser = argparse.ArgumentParser(description='Combine the csvs for the Zenodo area statistics record')
    parser.add_argument('--input_dir', required=True, help='Folder with the areas, lengths and groups')
    parser.add_argument('--record_dir', required=True, help='Output folder, which should already contain category_codes.csv')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_arguments()
    build_zenodo_area_stats(args.input_dir, args.record_dir)
