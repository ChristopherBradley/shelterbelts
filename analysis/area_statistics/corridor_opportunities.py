#!/usr/bin/env python
"""
This file creates tifs of the grassland and cropland without trees within 10, 20, 30, 40 and 50 m of a hydroline or road.

Values 1-5 are within 10-50 m of a hydroline and 6-10 are within 10-50 m of a road. A pixel belongs to the nearest line,
or the hydroline in a tie. The pixels directly on a line are left out, since they're often the road or water itself.

Usage:
    python corridor_opportunities.py indices_more_windmethod_masked/*_merged_opportunities.tif --outdir distance_tifs
"""

import argparse
from pathlib import Path

import numpy as np
import rasterio

from area_utils import disk, sample_lines

MAX_DISTANCE = 5  # pixels


def distance_to_line(feature, transform, shape):
    """Pixels to the nearest hydroline or road, or 255 if it's more than 50 m away"""
    samples = sample_lines(feature, transform, shape)
    distance = np.full(shape, 255, dtype='uint8')
    for radius in range(MAX_DISTANCE, -1, -1):
        for dy, dx in disk(radius):
            row = np.clip(samples['row'] + dy, 0, shape[0] - 1)
            col = np.clip(samples['col'] + dx, 0, shape[1] - 1)
            distance[row, col] = radius
    return distance


def corridor_opportunities(opportunities_tif, outdir):
    """Save a tif of the distance from each planting opportunity to the nearest hydroline or road"""
    with rasterio.open(opportunities_tif) as src:
        plantable = np.isin(src.read(1), [15, 17])
        profile = src.profile
        transform, shape = src.transform, src.shape

    hydroline = distance_to_line('hydroline', transform, shape)
    road = distance_to_line('road', transform, shape)
    plantable &= (hydroline > 0) & (road > 0)

    near_hydroline = plantable & (hydroline <= road) & (hydroline <= MAX_DISTANCE)
    near_road = plantable & (road < hydroline) & (road <= MAX_DISTANCE)
    result = np.where(near_hydroline, hydroline, 0) + np.where(near_road, road + MAX_DISTANCE, 0)

    filename = Path(outdir) / Path(opportunities_tif).name.replace('_merged_opportunities', '_corridor_opportunities')
    profile.update(nodata=0, compress='deflate')
    with rasterio.open(filename, 'w', **profile) as dst:
        dst.write(result.astype('uint8'), 1)
    print(f'Saved: {filename}', flush=True)


def parse_arguments():
    parser = argparse.ArgumentParser(description='Create tifs of the planting opportunities by distance')
    parser.add_argument('tifs', nargs='+', help='Opportunities from the more shelterbelts configuration, since it has the 50 m buffer')
    parser.add_argument('--outdir', default='.')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_arguments()
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    for tif in args.tifs:
        corridor_opportunities(tif, args.outdir)
