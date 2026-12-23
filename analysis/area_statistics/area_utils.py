"""Paths and functions shared by the area statistics scripts."""

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import rasterize

OUTLINES = '/g/data/xe2/cb8590/Outlines'
AG_TILES = f'{OUTLINES}/BARRA_bboxs/barra_bboxs_ag.gpkg'
NLUM_TIF = f'{OUTLINES}/NLUM_v7_probSurf_2021_331_5_W_CER.tif'

# Boundary file, name column, code column
REGION_SETS = {
    'state': (f'{OUTLINES}/STE_2021_AUST_GDA2020.shp', 'STE_NAME21', 'STE_CODE21'),
    'ibra': (f'{OUTLINES}/ibra7_regions.gpkg', 'REG_NAME_7', 'REG_CODE_7'),
    'grdc': (f'{OUTLINES}/grdc_regions.gpkg', 'AEZ', 'AEZ'),
    'lga': (f'zip://{OUTLINES}/LGA_2025_AUST_GDA2020.zip', 'LGA_NAME25', 'LGA_CODE25'),
}

# File, layer, shelter category of the trees next to it
LINES = {
    'hydroline': ('/scratch/xe2/cb8590/hydrolines_state_20261213/HydroLines.fgb', 'HydroLines', 15),
    'road': (f'{OUTLINES}/2025_09_National_Roads.gdb', 'NationalRoads_2025_09', 17),
}
SAMPLE_SPACING = 10  # metres


def mercator_to_lonlat(x, y):
    """EPSG:3857 metres to degrees"""
    radius = 6378137
    return np.degrees(x / radius), np.degrees(2 * np.arctan(np.exp(y / radius)) - np.pi / 2)


def load_regions(region_set):
    """Dissolve the boundaries by name, with a region_id starting from 1"""
    path, name, _ = REGION_SETS[region_set]
    regions = gpd.read_file(path, columns=[name]).dropna(subset=name)
    regions = regions.rename(columns={name: 'region_name'}).dissolve('region_name').reset_index().to_crs('EPSG:3857')
    regions['region_id'] = np.arange(1, len(regions) + 1)
    return regions


def region_names(regions):
    """Names in the order of the region_id, with 0 for pixels outside every region"""
    return np.array(['outside', *regions['region_name']], dtype=object)


def burn(polygons, ids, transform, shape):
    """Rasterise the polygons, using the pixel centres"""
    bounds = rasterio.transform.array_bounds(*shape, transform)
    nearby = np.sort(polygons.sindex.query(shapely.box(*bounds), predicate='intersects'))
    if len(nearby) == 0:
        return np.zeros(shape, dtype='uint16')
    return rasterize(zip(polygons.geometry.iloc[nearby], ids[nearby]), out_shape=shape, transform=transform, dtype='uint16')


def load_nlum():
    """Pixels of the National Land Use Map with cropping or modified pasture, with a border of False"""
    with rasterio.open(NLUM_TIF) as src:
        return np.pad(src.read(1) != src.nodata, 1), src.transform


def nlum_index(nlum, x, y):
    """Row of each y and column of each x in the padded NLUM"""
    is_farmland, transform = nlum
    lon, lat = mercator_to_lonlat(x, y)
    row = np.floor((lat - transform.f) / transform.e).astype(int) + 1
    col = np.floor((lon - transform.c) / transform.a).astype(int) + 1
    return row.clip(0, is_farmland.shape[0] - 1), col.clip(0, is_farmland.shape[1] - 1)


def disk(radius):
    """Row and column offsets of the pixels within a radius"""
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    keep = x**2 + y**2 <= radius**2
    return list(zip(y[keep], x[keep]))


def sample_lines(feature, transform, shape):
    """Points every 10 m along the hydrolines or roads, with the kilometres of line each point represents"""
    path, layer, _ = LINES[feature]
    bounds = shapely.box(*rasterio.transform.array_bounds(*shape, transform))
    bbox = tuple(gpd.GeoSeries([bounds], crs='EPSG:3857').to_crs('EPSG:4283').total_bounds)
    lines = gpd.read_file(path, layer=layer, bbox=bbox)
    if feature == 'hydroline':
        lines = lines[~lines['FEATURETYPE'].isin(['Canal Line', 'Water Pipeline'])]
    lines = lines.to_crs('EPSG:3857').geometry.explode()
    lines = lines[lines.notna() & ~lines.is_empty].values

    length = shapely.length(lines)
    n_points = np.maximum(length // SAMPLE_SPACING, 1).astype(int)
    line_id = np.repeat(np.arange(len(lines)), n_points)
    point_id = np.arange(len(line_id)) - np.repeat(np.cumsum(n_points) - n_points, n_points)
    spacing = (length / n_points)[line_id]
    points = shapely.line_interpolate_point(lines[line_id], (point_id + 0.5) * spacing)
    x, y = shapely.get_coordinates(points).T

    samples = pd.DataFrame({
        'row': np.floor((y - transform.f) / transform.e).astype(int),
        'col': np.floor((x - transform.c) / transform.a).astype(int),
        'x': x, 'y': y,
        'length_km': spacing * np.cos(np.radians(mercator_to_lonlat(x, y)[1])) / 1000,
    })
    return samples[samples['row'].between(0, shape[0] - 1) & samples['col'].between(0, shape[1] - 1)]
