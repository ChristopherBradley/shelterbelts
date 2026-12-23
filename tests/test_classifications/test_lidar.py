import os

import numpy as np
import pytest
import geopandas as gpd

pdal = pytest.importorskip('pdal')

from shelterbelts.classifications.lidar import lidar, _get_laz_bounds
from shelterbelts.classifications._crown_dalponteCIRC_numba import crowns_to_gpkg
from shelterbelts.utils.filepaths import laz_sample, dem_h_sample


def test_laz_bounds_without_pdal_on_path(monkeypatch):
    """Reading LAZ bounds uses the python-pdal bindings, not a `pdal` executable on PATH.

    An environment created outside the default conda prefix, or a notebook kernel started
    without activating one, can import pdal fine while having no pdal on PATH at all.
    """
    monkeypatch.setenv('PATH', '')

    minx, miny, maxx, maxy, crs = _get_laz_bounds(laz_sample)

    assert minx < maxx and miny < maxy
    assert 'GDA94 / MGA zone 55' in crs
    assert _get_laz_bounds(laz_sample, epsg=28355)[4] == 'EPSG:28355'


def test_lidar_category5_binary():
    """Binary raster using existing 'Tall Vegetation' (category 5) classifications."""
    counts, da_tree = lidar(
        laz_sample,
        outdir='outdir',
        stub='lidar_cat5',
        category5=True,
        binary=True,
        resolution=1,
    )
    assert counts is not None and da_tree is not None
    assert da_tree.dtype.name == 'uint8'
    assert set(da_tree.values.flatten().tolist()).issubset({0, 1})
    assert os.path.exists('outdir/lidar_cat5_woodyveg_res1_cat5.tif')


def test_lidar_chm_percent_cover():
    """Canopy height model and percent cover raster using pdal's hag_nn algorithm."""
    chm, da_tree = lidar(
        laz_sample,
        outdir='outdir',
        stub='lidar_CHM',
        resolution=1,
    )
    assert chm is not None and da_tree is not None
    assert da_tree.dtype.name == 'uint8'
    assert os.path.exists('outdir/lidar_CHM_chm_res1.tif')
    assert os.path.exists('outdir/lidar_CHM_percentcover_res1_height2m.tif')


def test_lidar_height_threshold():
    """Changing the height threshold filters out shorter vegetation."""
    chm, da_tree_low = lidar(
        laz_sample,
        outdir='outdir',
        stub='lidar_ht2',
        resolution=1,
        height_threshold=2,
    )
    chm, da_tree_high = lidar(
        laz_sample,
        outdir='outdir',
        stub='lidar_ht10',
        resolution=1,
        height_threshold=10,
    )
    assert int(da_tree_high.sum()) <= int(da_tree_low.sum())


def test_lidar_dem():
    """Providing a DEM skips filters.smrf and still produces a CHM and percent cover raster."""
    chm, da_tree = lidar(
        laz_sample,
        outdir='outdir',
        stub='lidar_dem',
        resolution=1,
        dem=dem_h_sample,
    )
    assert chm is not None and da_tree is not None
    assert da_tree.dtype.name == 'uint8'
    assert os.path.exists('outdir/lidar_dem_chm_res1.tif')
    assert os.path.exists('outdir/lidar_dem_percentcover_res1_height2m.tif')


def test_lidar_delineate_crowns():
    """delineate_crowns=True produces a GeoPackage of tree crown polygons."""
    import geopandas as gpd
    lidar(
        laz_sample,
        outdir='outdir',
        stub='lidar_crowns',
        resolution=1,
        delineate_crowns=True,
    )
    gpkg_path = 'outdir/lidar_crowns_crowns.gpkg'
    assert os.path.exists(gpkg_path)
    crowns = gpd.read_file(gpkg_path)
    assert len(crowns) > 0
    assert 'treeID' in crowns.columns
    assert 'p95_height_m' in crowns.columns
    assert crowns['p95_height_m'].min() > 0


def test_lidar_crown_parameters():
    """Dalponte 2016 vs Pucino 2026 defaults produce different crown areas"""

    lidar(laz_sample, outdir='outdir', stub='lidar_crown_params', resolution=1, just_chm=True)
    chm_tif = 'outdir/lidar_crown_params_chm_res1.tif'

    gdf_dalponte = crowns_to_gpkg(
        chm_tif, 'outdir', 'crowns_dalponte2016',
        height_threshold=2, max_crown_m=10, th_seed=0.45, th_crown=0.55,
    )
    gdf_pucino = crowns_to_gpkg(
        chm_tif, 'outdir', 'crowns_pucino2026',
        height_threshold=2, max_crown_m=30, th_seed=0.01, th_crown=0.4,
    )
    area_dalponte = gdf_dalponte.geometry.area.sum()
    area_pucino = gdf_pucino.geometry.area.sum()
    assert area_dalponte != area_pucino, (
        f"Expected different total crown areas for the two parameter sets, "
        f"got {area_dalponte:.1f} m² (Dalponte 2016) vs {area_pucino:.1f} m² (Pucino 2026)"
    )


def test_lidar_crown_window():
    """A smaller search window finds more tree tops."""
    for window in (3, 5):
        lidar(laz_sample, outdir='outdir', stub=f'lidar_window{window}', resolution=1, delineate_crowns=True, crown_window_m=window)
    assert len(gpd.read_file('outdir/lidar_window3_crowns.gpkg')) > len(gpd.read_file('outdir/lidar_window5_crowns.gpkg'))


def test_lidar_no_save_crowns_gpkg():
    """save_crowns_gpkg=False still delineates the crowns but doesn't save them."""
    lidar(laz_sample, outdir='outdir', stub='lidar_no_gpkg', resolution=1, delineate_crowns=True, save_crowns_gpkg=False)
    assert os.path.exists('outdir/lidar_no_gpkg_chm_crowns_res1.tif')
    assert not os.path.exists('outdir/lidar_no_gpkg_crowns.gpkg')


def test_lidar_uint8():
    """uint8=True produces a uint8 CHM clipped to crown polygons."""
    chm, da_tree = lidar(
        laz_sample,
        outdir='outdir',
        stub='lidar_uint8',
        resolution=1,
        uint8=True,
        delineate_crowns=True,
    )
    assert chm is not None
    assert os.path.exists('outdir/lidar_uint8_chm_crowns_res1_uint8.tif')


def test_lidar_resolution():
    """Changing the output resolution produces a coarser percent cover raster."""
    chm, da_tree_1m = lidar(
        laz_sample,
        outdir='outdir',
        stub='lidar_res1',
        resolution=1,
    )
    chm, da_tree_5m = lidar(
        laz_sample,
        outdir='outdir',
        stub='lidar_res5',
        resolution=5,
    )
    assert da_tree_5m.dtype.name == 'uint8'
    assert os.path.exists('outdir/lidar_res5_chm_res1.tif')
    assert os.path.exists('outdir/lidar_res5_percentcover_res5_height2m.tif')
    assert da_tree_5m.shape[0] < da_tree_1m.shape[0]
    assert da_tree_5m.shape[1] < da_tree_1m.shape[1]


@pytest.mark.parametrize('category5', [True, False])
def test_lidar_one_return_fills_one_cell(category5):
    """Each canopy return only fills the 1 m cell it falls in, so crowns don't get an extra rim."""
    # Flat ground with a return every 0.5 m, and two 10 m high vegetation returns
    x, y = np.meshgrid(np.arange(0.25, 30, 0.5), np.arange(0.25, 30, 0.5))
    ground = [(x, y, 0, 2) for x, y in zip(x.ravel(), y.ravel())]
    vegetation = [(10.5, 10.5, 10, 5), (20.5, 20.5, 10, 5)]
    points = np.array(ground + vegetation, dtype=[('X', 'f8'), ('Y', 'f8'), ('Z', 'f8'), ('Classification', 'u1')])
    points['X'] += 600000
    points['Y'] += 6200000
    laz = 'outdir/two_returns.laz'
    pdal.Writer.las(laz, a_srs='EPSG:28355', offset_x='auto', offset_y='auto').pipeline(points).execute()

    _, percent_cover = lidar(laz, outdir='outdir', stub='lidar_two_returns', resolution=1, category5=category5)

    assert int((percent_cover > 0).sum()) == 2
