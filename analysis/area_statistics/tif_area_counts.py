#!/usr/bin/env python
"""
This file calculates the area of each pixel value in each region, across many GeoTIFFs.

There are two extents: every pixel in the 4 km tiles used to run the pipeline, and just the pixels with cropping or
modified pasture in the 250 m National Land Use Map (NLUM).

Usage:
    python tif_area_counts.py indices_default_windmethod_masked/*_merged_shelter_categories.tif \
        --output_csv areas/2025_default_windmethod_shelter_categories.csv
"""

import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from area_utils import AG_TILES, REGION_SETS, burn, load_nlum, load_regions, mercator_to_lonlat, nlum_index, region_names

CHUNK_ROWS = 1024
N_VALUES = 256  # The tifs are uint8


def pixel_grids(nlum, transform, shape):
    """Whether each pixel is on cropping or modified pasture, and its area on the ground in hectares"""
    x = transform.c + (np.arange(shape[1]) + 0.5) * transform.a
    y = transform.f + (np.arange(shape[0]) + 0.5) * transform.e
    on_nlum = nlum[0][np.ix_(*nlum_index(nlum, x, y))]
    _, lat = mercator_to_lonlat(x, y)
    area = np.cos(np.radians(lat))**2 * abs(transform.a * transform.e) / 10000
    return on_nlum, np.broadcast_to(area[:, None], shape)


def tif_area_counts(tifs):
    """Number of pixels and hectares of each value, for each extent and region"""
    region_sets = {name: load_regions(name) for name in REGION_SETS}
    ag_tiles = gpd.read_file(AG_TILES).to_crs('EPSG:3857')
    nlum = load_nlum()

    totals = {}
    for tif in tifs:
        with rasterio.open(tif) as src:
            for start in range(0, src.height, CHUNK_ROWS):
                window = Window(0, start, src.width, min(CHUNK_ROWS, src.height - start))
                transform = src.window_transform(window)
                values = src.read(1, window=window)
                on_nlum, area = pixel_grids(nlum, transform, values.shape)

                in_tiles = burn(ag_tiles, np.ones(len(ag_tiles), int), transform, values.shape) > 0
                values, on_nlum, area = values[in_tiles], on_nlum[in_tiles], area[in_tiles]
                for region_set, regions in region_sets.items():
                    region_id = burn(regions, regions['region_id'].values, transform, in_tiles.shape)[in_tiles]
                    region_value = region_id.astype(int) * N_VALUES + values
                    n = (len(regions) + 1) * N_VALUES
                    for extent, mask in {'4km_tiles': slice(None), '250m_nlum': on_nlum}.items():
                        total = totals.setdefault((region_set, extent), np.zeros((2, n)))
                        total[0] += np.bincount(region_value[mask], minlength=n)
                        total[1] += np.bincount(region_value[mask], area[mask], minlength=n)
        print(f'Counted: {tif}', flush=True)

    tables = []
    for (region_set, extent), (pixel_count, area_ha) in totals.items():
        i = np.flatnonzero(pixel_count)
        tables.append(pd.DataFrame({
            'extent': extent, 'region_set': region_set, 'region_name': region_names(region_sets[region_set])[i // N_VALUES],
            'value': i % N_VALUES, 'pixel_count': pixel_count[i].astype(int), 'area_ha': area_ha[i],
        }))
    return pd.concat(tables)


def parse_arguments():
    parser = argparse.ArgumentParser(description='Calculate the area of each pixel value in each region')
    parser.add_argument('tifs', nargs='+', help='uint8 GeoTIFFs in EPSG:3857')
    parser.add_argument('--output_csv', required=True)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_arguments()
    tif_area_counts(args.tifs).to_csv(args.output_csv, index=False)
    print(f'Saved: {args.output_csv}')
