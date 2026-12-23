# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     notebook_metadata_filter: jupytext,-widgets,-varInspector,-jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Area Statistics by Region
#
# This notebook reads the area statistics record available on Zenodo ({TODO: Zenodo DOI}) and draws charts for one
# region. The region can be Australia, a state or territory, an Interim Biogeographic Regionalisation for
# Australia (IBRA) 7 bioregion, a Grains Research and Development Corporation (GRDC) agro-ecological zone or
# a local government area (LGA).
#
# The functions are in `shelterbelts.utils.essd_stats` and depend on geopandas and matplotlib.

# %% [markdown]
# ## Setup
# `DATA_DIR` is the folder of the downloaded record (the same folder as the notebook by default). `REGION` can be a
# name or a code from `regions.csv`.

# %%
from shelterbelts.utils.essd_stats import (find_regions, load_region, summary_table, plot_land_cover,
                                           plot_extents, plot_configurations, configuration_table, plot_years,
                                           year_table, plot_categories_by_region, plot_opportunities,
                                           opportunity_table, group_table, plot_map)

DATA_DIR = '.'

# national, state, ibra, grdc or lga
REGION_SET = 'lga'

# Hilltops is the LGA around Young in New South Wales
REGION = 'Hilltops'

# 250m_nlum is the cropping and modified-pasture land of the National Land Use Map, used for the totals in the
# paper. 4km_tiles is every pixel of the 4 km tiles.
EXTENT = '250m_nlum'

# %%
region = load_region(REGION, REGION_SET, extent=EXTENT, data_dir=DATA_DIR)

# %% [markdown]
# ## Summary
# Each table row is one year and configuration of the Sentinel-2 U-Net in the selected region.

# %%
summary_table(region)

# %% [markdown]
# ## Land cover and tree categories
# The upper bar splits the land of the region into tree cover, grassland, cropland and other land. The lower bar
# splits the tree cover into the seven categories, using the 2025 Sentinel-2 U-Net default configuration.

# %%
plot_land_cover(region)

# %% [markdown]
# ## Tree cover at the two extents
# The 4 km computed extent is every pixel of the 4 km tiles that contain agricultural land, used to run the pipeline at scale (and hence contains a lot of nearby forests surrounding the cultivated land). The 250 m agricultural extent is just the National Land Use Map pixels of cropping and modified pasture, which were used in the area statistics reported in the paper.

# %%
plot_extents(region)

# %% [markdown]
# ## Configuration sensitivity
# Area of each tree category in the three wind configurations using the 2025 Sentinel-2 U-Net. Bars are the
# default configuration, circles the less and diamonds the more shelterbelts configuration. The axis is broken
# where one category is much larger than the others.

# %%
plot_configurations(region)
configuration_table(region)

# %% [markdown]
# ## Tree cover by year
# Tree cover from 2017 to 2026 using the Sentinel-2 U-Net default configuration. A pixel is tree cover when
# the U-Net confidence is at least 50. A category with little area in 2017 can swing by a large percentage
# in panel (b), so read it together with the table below.

# %%
plot_years(region)
year_table(region)

# %% [markdown]
# ## Tree categories compared with other regions
# The 2025 Sentinel-2 U-Net default configuration. For an LGA the comparison is every LGA in
# the same state with agricultural land, otherwise all regions are compared. The chosen region is in bold. 

# %%
plot_categories_by_region(region)

# %% [markdown]
# ## Planting opportunities
# Panel (a) splits the length of hydroline and road by what is within 10 m of the line: existing tree cover
# (Trees in Gullies or Trees next to Roads), grassland or cropland without trees, or other land. 
#
# Panel (b) is
# the area of the existing tree cover, followed by the grassland and cropland without trees within 10 - 50 m of
# the line.

# %%
plot_opportunities(region)
opportunity_table(region)

# %% [markdown]
# ## Tree groups
# A group belongs to the region that contains the midpoint of its centreline. Each Patch Core group includes the Patch Edge pixels around it, and Scattered Trees are
# not delineated into groups.

# %%
group_table(region)

# %% [markdown]
# ## Map of the regions
# Each region coloured by the share of its agricultural land covered by one tree category, using the 2025
# Sentinel-2 U-Net default configuration. `boundary_dir` is the folder of the boundary files listed in the README and below. 
#
# You can download the boundaries from these links. Don't unzip or rename the files:
# - States and territories: [STE_2021_AUST_SHP_GDA2020.zip](https://www.abs.gov.au/statistics/standards/australian-statistical-geography-standard-asgs/edition-3-july-2021-june-2026/access-and-downloads/digital-boundary-files/STE_2021_AUST_SHP_GDA2020.zip)
# - IBRA 7 bioregions: [IBRA7_regions.zip](https://www.arcgis.com/sharing/rest/content/items/8f7e2436a6d5436ca001fa7f2aee3fd8/data)
# - GRDC agro-ecological zones: [aez.gpkg](https://github.com/AAGI-AUS/GRDC_AEZ/raw/main/aez.gpkg)
# - Local government areas: [LGA_2025_AUST_GDA2020.zip](https://www.abs.gov.au/statistics/standards/australian-statistical-geography-standard-asgs/edition-3-july-2021-june-2026/access-and-downloads/digital-boundary-files/LGA_2025_AUST_GDA2020.zip)

# %%
plot_map(region, measure=18, boundary_dir='.')

# %% [markdown]
# ### Tree Category Codes
# | Code | Category | Definition |
# | --- | --- | --- |
# | 11 | Scattered Trees | Cluster smaller than the minimum patch size |
# | 12 | Patch Core | Further than the edge size inside a core, and above the minimum core size |
# | 13 | Patch Edge | Within the edge size of a patch core |
# | 15 | Trees in Gullies | Within the buffer width of a hydroline |
# | 17 | Trees next to Roads | Within the buffer width of a road |
# | 18 | Linear Patches | Longer than the minimum length, and narrower than the maximum width |
# | 19 | Non-linear Patches | Remaining tree groups |
# | `'tree_pct'` | All tree cover | Tree cover as a share of agricultural land |
#
# The codes of the grassland, cropland and other land cover classes are also shown in `category_codes.csv`.
