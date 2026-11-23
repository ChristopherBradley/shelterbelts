---
title: 'Shelterbelts: A Python library for characterising farmland tree groups and their influence on nearby pasture and cropland'
tags:
  - Python
  - remote sensing
  - agriculture
  - agroforestry
  - shelterbelts
  - windbreaks
  - Sentinel-2
  - Australia
authors:
  - name: Christopher Bradley
    orcid: 0009-0008-2291-8433
    affiliation: 1
    corresponding: true
  - name: John T. Burley
    orcid: 0000-0003-4702-5056
    affiliation: 1
  - name: Nicolas Pucino
    orcid: 0000-0001-6260-6647
    affiliation: 2
  - name: Justin Borevitz
    orcid: 0000-0001-8408-3699
    affiliation: 1
affiliations:
  - name: Australian National University, Canberra, Australia
    index: 1
  - name: Climate Friendly, Sydney, Australia
    index: 2
date: 15 October 2026
bibliography: paper.bib
---

# Summary

Shelterbelts is an open source Python library for mapping and categorising groups of trees in agricultural landscapes, and the shelter they provide to nearby pixels based on wind direction or density of tree cover.

Starting from a binary tree raster, pixels are labelled into ecologically meaningful categories based on their structure and location including: scattered trees, forest core and edge, riparian and road buffers, other linear (windbreaks/tree-rows) and non-linear patches. The library also provides functions to fetch wind, elevation, road, hydroline, land cover, and canopy height data. It can also be used to process LiDAR through crown delineation, or train a new model to predict annual tree cover from satellite imagery.

The software was designed and tested in Australia but can be applied anywhere. It can be run locally in jupyter notebooks or at scale in high-throughput environments such as the National Computational Infrastructure (NCI).

An Australia-wide map of shelterbelt classifications can be viewed in this Earth Engine App: <https://christopher-bradley-phd.projects.earthengine.app/view/shelterbelts>

# Statement of Need

Shelterbelts - also known as windbreaks or tree rows - can provide multiple benefits for agriculture, biodiversity and climate. Specifically they can protect crops, pastures and livestock from weather extremes, provide corridors for biodiversity, and mitigate climate change through carbon drawdown [@ewer2023; @udawatta2022]. The farm production benefits may happen indirectly due to reduced erosion from wind and water, reduced nutrient runoff, increased soil fertility from carbon sequestration, and increased pollinator abundance and beneficial insect predators [@reid2018]. Strong gusts or chronic winds can also alter plant growth habits (for example with smaller leaves, shorter and wider stems, and less fruits and seeds), and cause damage through crop lodging, abrasion, and leaf tearing or folding, all of which can cause severe water loss, entry of pathogens, or even wilting and death [@gardiner2016].

Due to this multitude of mechanisms, the magnitude and specific benefits from shelterbelts is highly variable depending on factors such as local seasonal climate, topography, crop type and wind regime [@cleugh2002; @baker2025]. Similarly, the magnitude of biodiversity benefits depends on factors such as patch sizes and connectivity, as well as water availability due to the topographic position [@lindenmayer2009a; @lindenmayer2009b]. This variability means it is hard to quantify the actual benefits of existing trees and potential of new plantings at specific sites. This uncertainty reduces the likelihood of adoption [@powell2009].

An added complexity is choosing the configuration of where to plant new shelterbelts [@fleming2019]. Some guidelines suggest planting along contours [@greeningaustralia2014], ridges [@watson2019], gullies [@wentworth2024], roadsides [@new2021], or anywhere to achieve a certain density of tree cover [@bird1992]. Regardless of where they go, there is a clear desire to add large numbers of trees to farmland landscapes for carbon drawdown and resilience to future climate extremes [@daff2025], so new tools to help optimize where these should go are urgently needed [@nsw2022], while also maintaining some prime agriculture capacity.

Improvements in satellite imagery over the last decade means there is potential to map variability of productivity due to shelterbelts at scale, similar to work done for conservation tillage [@cambron2024] and crop rotations [@kluger2025]. But a lack of available tools has led to studies like @liu2022 using more manual methods, which limits the scale of analyses that can be done. There is a clear need for scalable and adjustable tools that can create ecologically and agriculturally relevant data about farmland trees and shelter to better understand their current distributions, benefits, and opportunities.

# State of the Field

There exist many described methods in the literature that helped inspire aspects of the Shelterbelts software, but often the code is proprietary or simply not released. Land cover mapping and canopy height models are rapidly improving [@potapov2021; @zanaga2022; @lang2023; @tolan2024; @brandt2026]. However these kinds of studies generally do not look further at the spatial arrangement of tree cover to characterise tree groups.

Moving past regular tree-cover, @wolstenholme2025 used aerial imagery to map hedgerows in a county in the UK. At a larger scale, @muro2025 used PlanetScope satellite imagery to map hedgerows across Germany and calculated the centerline and length of all polygons using the ArcGIS centerline tool. They later released the polygons and centerlines on Zenodo [@muro2025data].

@hopkins2025 also used aerial imagery to map windbreaks in 35 counties in the United States using ArcGIS Pro. They used the Straight and Narrow Feature Index and Windbreak Sinuosity Index demonstrated by @liknes2017. This was developed as an alternative to a method proposed by @aksoy2010 which skeletonizes features and checks the width along the skeleton to define windbreaks. Later, @deng2023 proposed another method for identifying shelterbelts that finds the endpoints of each feature and joins the centerlines, to connect shelterbelts with gaps in them. @hopkins2025 also proposed incorporating vector data to distinguish riparian buffers from other woody features, but did not implement this.

Instead of a pixel-based approach, @wiseman2009 applied object-oriented image analysis on aerial imagery using the commercial software Definiens Professional, to identify shelterbelts in the North Cypress municipality in Canada, along with attributes including the length and width of each shelterbelt. @thompson2023 used the same commercial software (now renamed Trimble eCognition) to identify hedgerows and windbreaks from aerial imagery in 3 counties in California, and find adoption hotspots. @yang2021 also used eCognition to do object segmentation on satellite imagery in a 20km region in North East China, to identify shelterbelts and estimate widths. Then they used linear regression to estimate porosity and height, and calculated euclidean distance in ArcGIS to estimate wind reduction nearby. Similarly, @stewart2024 described methods for modelling changes in crop and pasture productivity, drawing on research published afterwards by @baker2025, and later released an R package called shadesheltr that implements these methods [@stewart2026]. Despite this wide range of methods, no previous study has produced an open-source pipeline for identifying and classifying shelterbelts that can be run at (inter)national scale in a reproducible manner over multi year datasets.

There are a number of landscape ecology libraries that calculate patch and class metrics such as FragStats [@mcgarigal2023], landscapemetrics [@hesselbarth2019] and PyLandStats [@bosch2019], however none of these libraries produce shelterbelt specific metrics such as the width, length and orientation.

# Software Design

## Workflows

Shelterbelts is a modular program that can be adapted to support different priorities and assumptions about how tree configurations matter to the landscape. It supports six main workflows in increasing complexity:

1. Browse the pre-computed Australia-wide classifications in the Earth Engine App.
2. Use indices_latlon to auto-download the global canopy height model [@brandt2026] and generate shelter categories and metrics for a specific location.
3. Download your own tree raster from another source and use the indices_tif function to generate shelter categories and metrics for that raster.
4. Download a laz file and use the lidar function to generate a tree raster before indices_tif.
5. Use sentinel_dea.py to download sentinel imagery and apply the bundled neural network model to generate a tree raster, before applying indices_tif.
6. Use sentinel_nci and a folder of tree tif files to train your own model that predicts tree rasters, then apply this to a new location and pass the output into the indices_tif function.

![Flow chart of usage and underlying design of the Shelterbelts repository.\label{fig:flowchart}](flowchart.png)

![Example geolocated output tif files at each stage of the pipeline.\label{fig:pipeline}](pipeline.png)

## Principles

Each stage of the pipeline has the option to generate an intermediate file for further analysis, or pass to the next stage of the pipeline (reducing read/write overhead and improving performance). These intermediate files are stored as GeoTIFFS, usually with the uint8 datatype and an embedded colour map for viewing in QGIS. When running at scale, the canopy height or percent tree cover rasters can also be stored as uint8, since the uncertainty in these datasets is generally higher than 1m height or 1% cover, and this greatly reduces the compute and storage costs. Most source files have a corresponding Jupyter Notebook, test file, and Sphinx documentation with additional doctests and plot directives. We have prioritised testing common scenarios and past known failure mechanisms over test completeness to better support fast iterative development. Each module also has a command line interface to support running in a high-throughput environment such as the National Computational Infrastructure (NCI).

# Research Impact Statement

The Shelterbelts pipeline has been run across all agricultural regions of Australia (228.7 million hectares) at 10m resolution using six parameter configurations: default, high and low thresholds, for both the wind-direction and tree-cover methods. These maps are publicly available in an Earth Engine app [@gorelick2017] at <https://christopher-bradley-phd.projects.earthengine.app/view/shelterbelts>, where users can select a region of interest and download any layer as GeoTIFF. Annual maps of these categories, and regional summary statistics in Australia's bioregions, GRDC cropping zones, and local government areas, will be released in a companion data paper. These could be used for annual monitoring of farmland trees in Australia.

Another future research direction is to address uncertainty about context-dependent benefits of shelterbelts that may hinder adoption. The software can be used to map variability in benefits at large spatial scales by providing gridded estimates of the degree of shelter provided in different categories, which can then be aligned with satellite derived productivity estimates. These kinds of analyses could complement the growing policy and public funding support to plant trees on farms for benefits including carbon drawdown, biodiversity, and agricultural resilience.

# Acknowledgements

This work used computational resources provided by the National Computational Infrastructure (NCI Australia). We thank Geoscience Australia, Digital Earth Australia, and the developers of the open-source software used in this work.

# AI Usage Disclosure

Various versions of Claude Code were used to assist with software development, particularly debugging and proofreading. The authors take full responsibility for the software and manuscript.

# References
