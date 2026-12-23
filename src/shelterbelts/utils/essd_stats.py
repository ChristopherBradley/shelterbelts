"""Charts and tables for one region, from the Zenodo area statistics record of the Sentinel-2 U-Net layers.

The record gives the area of each raster code (``area_<set>.csv``), the tree group statistics
(``patch_<set>.csv``) and the planting opportunities along hydrolines and roads (``line_length_<set>.csv`` and
``opportunity_area_<set>.csv``) of Australia, each state and territory, IBRA 7 bioregion, GRDC agro-ecological
zone and local government area, for each year and configuration in the record. ``load_region`` reads the rows of
one region, and each ``plot_*`` or ``*_table`` function draws one chart or table from them. Functions that
show a single year use the latest year of the record unless ``year`` is given. Only pandas and matplotlib
are needed, plus geopandas for ``plot_map``.
"""

import functools
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator


# The colours embedded in the released GeoTIFFs, so a category looks the same here, in the paper and in QGIS
CAT_LABELS = {11: 'Scattered Trees', 12: 'Patch Core', 13: 'Patch Edge', 15: 'Trees in Gullies',
              17: 'Trees next to Roads', 18: 'Linear Patches', 19: 'Non-linear Patches'}
CAT_RGB = {11: (122, 82, 0), 12: (8, 79, 0), 13: (14, 138, 0), 15: (29, 153, 105), 17: (129, 146, 124),
           18: (190, 160, 60), 19: (165, 195, 45)}
CAT_COLOURS = {k: '#%02x%02x%02x' % v for k, v in CAT_RGB.items()}

# The order of the categories in the charts, from the most to the least manageable category
CAT_ORDER = [18, 17, 15, 11, 13, 12, 19]
WHITE_TEXT = (11, 12, 13, 15)

# The features of the planting opportunities, and the shelter_categories code of the trees next to them
FEATURES = {'hydroline': ('Hydrolines', 15), 'road': ('Roads', 17)}
LINE_CLASSES = ['existing tree cover', 'grassland or cropland', 'other']
DISTANCES = [10, 20, 30, 40, 50]
# Existing tree cover, then each distance
FEATURE_COLOURS = {'hydroline': ['#1d9969', '#61b896', '#83c7ad', '#a5d6c3', '#c0e2d5', '#dbefe7'],
                   'road': ['#81927c', '#a7b3a3', '#bac3b7', '#cdd3cb', '#dce0da', '#ebeeea']}
OTHER_COLOUR = '#d9d9d4'

PRODUCT = 'unet'
DEFAULT_CONFIG = 'default_windmethod'
# Every configuration the record can hold, in the order of the summary table
CONFIG_LABELS = {'default_windmethod': 'Default', 'less_windmethod': 'Less shelterbelts',
                 'more_windmethod': 'More shelterbelts', 'default_percentmethod': 'Default with the density rule',
                 'less_percentmethod': 'Less shelterbelts with the density rule',
                 'more_percentmethod': 'More shelterbelts with the density rule'}
REGION_WORDS = {'state': 'state', 'ibra': 'bioregion', 'grdc': 'zone', 'lga': 'LGA'}

# Names of the boundary file, as downloaded first, and the column that matches region_code
BOUNDARY_FILES = {
    'state': (['STE_2021_AUST_SHP_GDA2020.zip', 'STE_2021_AUST_GDA2020.shp'], 'STE_CODE21'),
    'ibra': (['IBRA7_regions.zip', 'ibra7_regions.shp', 'ibra7_regions.gpkg'], 'REG_CODE_7'),
    'grdc': (['aez.gpkg', 'grdc_regions.gpkg'], 'AEZ'),
    'lga': (['LGA_2025_AUST_GDA2020.zip'], 'LGA_CODE25'),
}

INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e3e3df'
DEFAULT_BAR, BLUE = '#b8b8b2', '#2a78d6'
LAND_COLOURS = {'Tree cover': '#3f7f36', 'Grassland': '#f4f08a', 'Cropland': '#f3c6fa', 'Other': '#e2e2de'}
SHORT_NAMES = {'Australian Capital Territory': 'ACT'}

# Colour steps (% of agricultural land) and colours of the map, the last colour for values above the steps
MAP_STEPS = [0, 0.1, 0.5, 1, 2, 3, 5]
MAP_COLOURS = ['#fffbe6', '#fee391', '#fec44f', '#fe9929', '#e0640f', '#a63603', '#4a1c04']
MAP_LAND, MAP_BORDER, MAP_ZONE = '#ececea', '#8c8c8c', '#555555'
# East of the mainland and west of Lord Howe Island, in Australian Albers
MAINLAND_XMAX = 2.15e6
# The zones with the least agricultural land, which the paper's map does not outline
ZONES_LEFT_OUT = ['WA Mallee', 'WA Ord', 'Qld Atherton', 'Qld Burdekin']

PAPER_STYLE = {
    'font.family': 'sans-serif', 'font.sans-serif': ['Nimbus Sans', 'Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': MUTED,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
    'grid.color': GRID, 'grid.linewidth': 0.7, 'legend.frameon': False, 'figure.dpi': 110,
}


@dataclass
class Region:
    """One region of the record, with the area rows of the region and of its whole region set."""
    name: str
    code: str
    region_set: str
    state: object
    extent: str
    data_dir: Path
    area: pd.DataFrame = field(repr=False)
    area_set: pd.DataFrame = field(repr=False)
    regions: pd.DataFrame = field(repr=False)


# ---------------------------------------------------------------------------
# Reading the record
# ---------------------------------------------------------------------------

def read_table(kind, region_set, data_dir='.'):
    """Read <kind>_<set>.csv, e.g. area_lga.csv, keeping the region and category codes as text."""
    return pd.read_csv(Path(data_dir) / f'{kind}_{region_set}.csv', dtype={'region_code': str, 'category': str})


def read_regions(data_dir='.'):
    """Read regions.csv, the code, name and state of every region."""
    path = Path(data_dir) / 'regions.csv'
    if not path.exists():
        raise FileNotFoundError(f'No regions.csv in {Path(data_dir).resolve()}. '
                                'Set data_dir to the folder of the downloaded record.')
    return pd.read_csv(path, dtype=str)


def find_regions(text, region_set=None, data_dir='.'):
    """Regions whose name contains the text, ignoring case."""
    regions = read_regions(data_dir)
    r = regions[regions['region_name'].str.contains(text, case=False, na=False)]
    if region_set is not None:
        r = r[r['region_set'] == region_set]
    return r[['region_set', 'region_code', 'region_name', 'state']]


def load_region(region='Australia', region_set='national', extent='250m_nlum', data_dir='.'):
    """Read the area rows of one region.

    Parameters
    ----------
    region : str
        A region name or code from regions.csv, ignored when region_set is 'national'
    region_set : str
        national, state, ibra, grdc or lga
    extent : str
        250m_nlum (the cropping and modified-pasture land of the National Land Use Map) or 4km_tiles (every pixel
        of the 4 km tiles)
    data_dir : str or Path
        The folder of the downloaded record

    Returns
    -------
    Region
        Passed to the plot and table functions of this module
    """
    data_dir = Path(data_dir)
    regions = read_regions(data_dir)
    area_set = read_table('area', region_set, data_dir)
    if region_set == 'national':
        code, name, state = 'AUS', 'Australia', None
    else:
        match = regions[(regions['region_set'] == region_set)
                        & ((regions['region_name'] == str(region)) | (regions['region_code'] == str(region)))]
        if len(match) != 1:
            raise ValueError(f'{region!r} matches {len(match)} regions of {region_set}. Search with find_regions().')
        code, name, state = match.iloc[0][['region_code', 'region_name', 'state']]
    area = area_set[area_set['region_code'] == code]
    if area.empty:
        raise ValueError(f'{name} has no agricultural land in the record')
    print(f'{name}: {len(area):,} rows of area_{region_set}.csv')
    return Region(name, code, region_set, state, extent, data_dir, area, area_set, regions)


# ---------------------------------------------------------------------------
# Areas
# ---------------------------------------------------------------------------

def record_years(df, config=DEFAULT_CONFIG, layer='shelter_categories', product=PRODUCT):
    """The years of one configuration and layer in the rows of df, in order."""
    d = df[(df['product'] == product) & (df['config'] == config) & (df['layer'] == layer)]
    return sorted(int(y) for y in d['year'].dropna().unique())


def _year(region, year=None):
    """The year to show: the given one, or the latest year with every configuration (2025, since 2026 has only the default)."""
    if year is not None:
        return int(year)
    configs = region.area.groupby('year')['config'].nunique()
    return int(configs[configs == configs.max()].index.max())


def codes_ha(df, config=DEFAULT_CONFIG, year=2025, layer='shelter_categories', extent='250m_nlum', product=PRODUCT):
    """Area (ha) of each raster code for one configuration, year, layer and extent."""
    d = df[(df['product'] == product) & (df['config'] == config) & (df['layer'] == layer)
           & (df['extent'] == extent) & (df['year'] == year)]
    return d.groupby('value')['area_ha'].sum()


def _share(part, whole):
    return 100 * part / whole if whole > 0 else float('nan')


def summarise(a):
    """Land, tree cover and sheltered shares from the shelter_categories areas of one region.

    Land is every pixel the U-Net maps, so codes 0 (outside the tiles) and 255 (no data) are left out.
    """
    between = lambda lo, hi: a[(a.index >= lo) & (a.index <= hi)].sum()
    land = a.drop(index=[0, 255], errors='ignore').sum()
    tree = between(11, 19)
    grass, crop = between(30, 39), between(40, 49)
    grass_sh, crop_sh = between(32, 39), between(42, 49)
    return pd.Series({
        'Land (ha)': land,
        'Tree cover (ha)': tree,
        'Tree cover (% of land)': _share(tree, land),
        'Grassland sheltered (%)': _share(grass_sh, grass),
        'Cropland sheltered (%)': _share(crop_sh, crop),
    })


def summary_table(region):
    """Land, tree cover and sheltered farmland in each year and configuration of the record, for one region."""
    rows = {}
    for config, label in CONFIG_LABELS.items():
        for y in record_years(region.area, config):
            a = codes_ha(region.area, config, y, extent=region.extent)
            if len(a):
                rows[(y, label)] = summarise(a)
    summary = pd.DataFrame(rows).T.rename_axis(['Year', 'Configuration'])
    return summary.style.format('{:,.0f}', subset=['Land (ha)', 'Tree cover (ha)']).format(
        '{:.1f}', subset=summary.columns[2:])


def _configuration_ha(region, year):
    """Area (ha) of each tree category in the less, default and more shelterbelts wind configurations."""
    return pd.DataFrame({lvl: codes_ha(region.area, f'{lvl}_windmethod', year, extent=region.extent)
                         .reindex(CAT_ORDER, fill_value=0) for lvl in ('less', 'default', 'more')}).rename_axis(None)


def configuration_table(region, year=None):
    """The areas of plot_configurations, in thousand ha."""
    t = _configuration_ha(region, _year(region, year))
    return (t.rename(index=CAT_LABELS) / 1e3).round(2).add_suffix(' (thousand ha)')


def _year_ha(region, config=DEFAULT_CONFIG):
    """Area (ha) of each tree category in each year of one configuration."""
    return pd.DataFrame({y: codes_ha(region.area, config, y, extent=region.extent).reindex(CAT_ORDER, fill_value=0)
                         for y in record_years(region.area, config)}).T.rename_axis(columns=None)


def year_table(region, config=DEFAULT_CONFIG):
    """The areas of plot_years, in thousand ha."""
    years = _year_ha(region, config)
    return (years.rename(columns=CAT_LABELS).assign(Total=years.sum(axis=1)) / 1e3).round(2).rename_axis(
        'Area (thousand ha)')


def _region_totals(region, year=None, config=DEFAULT_CONFIG):
    """The region set to compare with, and the land, tree cover and category shares of each of its regions."""
    compare_set = 'state' if region.region_set == 'national' else region.region_set
    df = region.area_set if compare_set == region.region_set else read_table('area', compare_set, region.data_dir)
    d = df[(df['product'] == PRODUCT) & (df['config'] == config) & (df['year'] == _year(region, year))
           & (df['layer'] == 'shelter_categories') & (df['extent'] == region.extent)]
    t = d.pivot_table(index='region_code', columns='value', values='area_ha', aggfunc='sum', fill_value=0)
    cats = t.reindex(columns=CAT_ORDER, fill_value=0)
    out = pd.DataFrame({'name': d.groupby('region_code')['region_name'].first(),
                        'land_ha': t.drop(columns=[0, 255], errors='ignore').sum(axis=1),
                        'tree_ha': cats.sum(axis=1)})
    out['tree_pct'] = 100 * out['tree_ha'] / out['land_ha']
    for c in CAT_ORDER:
        out[c] = 100 * cats[c] / out['tree_ha']
    return compare_set, out.drop(index='outside', errors='ignore')


def _comparison(region, compare_set, totals, n=None, min_land_ha=1e5):
    """Codes of the regions to compare with the chosen one, largest tree cover first."""
    if compare_set == 'lga':
        regions = region.regions
        same_state = regions.loc[(regions['region_set'] == 'lga') & (regions['state'] == region.state), 'region_code']
        lgas = totals[totals.index.isin(same_state) & (totals['land_ha'] > 0)]
        keep = lgas.sort_values('tree_ha', ascending=False).index[:n].tolist()
    elif compare_set == 'state':
        keep = totals[totals['name'] != 'Northern Territory'].index.tolist()
    else:
        keep = totals[totals['land_ha'] >= min_land_ha].index.tolist()
    if region.code in totals.index and region.code not in keep:
        keep.append(region.code)
    return sorted(keep, key=lambda k: -totals.loc[k, 'tree_ha'])


def _opportunities(region):
    """Length (km) of each feature by class, and the area (ha) of existing trees and within each distance of it."""
    def pivot(kind, columns, values):
        d = read_table(kind, region.region_set, region.data_dir)
        d = d[(d['region_code'] == region.code) & (d['extent'] == region.extent)]
        return d.pivot_table(index='feature', columns=columns, values=values, aggfunc='sum').reindex(list(FEATURES))
    length = pivot('line_length', 'class', 'length_km').reindex(columns=LINE_CLASSES).fillna(0)
    area = pivot('opportunity_area', 'distance_m', 'area_ha').reindex(columns=DISTANCES).fillna(0)
    trees = codes_ha(region.area, year=_year(region), extent=region.extent)
    area.insert(0, 'existing', [trees.get(code, 0) for _, code in FEATURES.values()])
    return length, area


def opportunity_table(region):
    """The lengths and areas of plot_opportunities. The area within each distance includes the shorter distances."""
    length, area = _opportunities(region)
    area.columns = ['Existing tree cover'] + [f'Within {d} m' for d in DISTANCES]
    length.columns = [c.capitalize() for c in length]
    table = pd.concat({'Length (km)': length, 'Area (thousand ha)': area / 1e3}, axis=1)
    table = table.rename(index={k: label for k, (label, _) in FEATURES.items()}).rename_axis(None)
    return table.style.format({c: '{:,.0f}' if 'km' in c[0] else '{:,.2f}' for c in table.columns})


# The rows of group_table, the same as the tree groups table in the paper
GROUP_ROWS = [('18', 'Linear Patches'), ('17', 'Trees next to Roads'), ('15', 'Trees in Gullies'),
              ('12', 'Patch Core'), ('19', 'Non-linear Patches')]


def group_table(region, year=None, config=DEFAULT_CONFIG):
    """The tree groups of one region, for one year and wind configuration."""
    p = read_table('patch', region.region_set, region.data_dir)
    p = p[(p['product'] == PRODUCT) & (p['config'] == config) & (p['year'] == _year(region, year))
          & (p['extent'] == region.extent) & (p['region_code'] == region.code)]
    p = p.set_index('category').reindex([c for c, _ in GROUP_ROWS])
    scale, unit, _ = _area_axis(p['area_ha_sum'].max())
    total_area = f'Total area ({unit})'
    table = pd.DataFrame({
        'Category': [label for _, label in GROUP_ROWS],
        'Groups': p['n_groups'].fillna(0).astype(int).values,
        total_area: p['area_ha_sum'].values / scale,
        'Median area (ha)': p['area_ha_median'].values,
        'Centreline length (km)': p['centreline_length_m_sum'].values / 1000,
        'Median width (m)': p['skeleton_width_m_median'].values,
        'Median length (m)': p['centreline_length_m_median'].values,
        'Median perimeter (m)': p['perimeter_m_median'].values,
        'Perimeter (km)': p['perimeter_m_sum'].values / 1000,
    }).set_index('Category')
    return table.style.format({'Groups': '{:,}', total_area: '{:.2f}' if unit == 'M ha' else '{:,.0f}',
                               'Median area (ha)': '{:.2f}', 'Centreline length (km)': '{:,.0f}',
                               'Median width (m)': '{:.0f}', 'Median length (m)': '{:,.0f}',
                               'Median perimeter (m)': '{:,.0f}', 'Perimeter (km)': '{:,.0f}'}, na_rep='')


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _paper_style(func):
    """Draw the figure with the fonts, colours and spines of the paper's figures."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context(PAPER_STYLE):
            return func(*args, **kwargs)
    return wrapper


def _save_or_show(fig, filename):
    """Save the figure to file, or display it."""
    if filename:
        fig.savefig(filename, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved: {filename}')
    else:
        plt.show()


def fmt_area(ha, unit='ha'):
    """An area as text, in M ha from one million hectares up, or from 0.01 M ha up on an axis in M ha."""
    if ha >= 1e6 or (unit == 'M ha' and ha >= 1e4):
        return f'{ha / 1e6:.2f} M ha'
    return f'{round(ha, -2):,.0f} ha' if unit == 'M ha' else f'{ha:,.0f} ha'


def _area_axis(max_ha):
    """Scale, unit and tick format for an axis of hectares."""
    if max_ha >= 1e6:
        return 1e6, 'M ha', FuncFormatter(lambda x, _: f'{x:g}')
    return 1, 'ha', FuncFormatter(lambda x, _: f'{x:,.0f}')


def _land_name(region):
    return 'agricultural land' if region.extent == '250m_nlum' else 'land'


def _rowwise(handles, ncol):
    """Order legend entries so each row of an ncol legend reads left to right."""
    return [h for j in range(ncol) for h in handles[j::ncol]]


def _category_legend(ax, **kwargs):
    handles = _rowwise([Patch(facecolor=CAT_COLOURS[c], label=CAT_LABELS[c]) for c in CAT_ORDER], 3)
    ax.legend(handles=handles, ncol=3, handlelength=1.6, columnspacing=1.6, **kwargs)


def _category_share_bar(ax, y, shares, height=0.68, text=None):
    """One bar of the tree categories as shares of tree cover, labelled from 4.5% up."""
    left = 0
    for c in CAT_ORDER:
        v = shares[c]
        ax.barh(y, v, left=left, color=CAT_COLOURS[c], height=height, edgecolor='white', linewidth=1.2)
        if v >= 4.5:
            ax.text(left + v / 2, y, f'{v:.0f}', ha='center', va='center', fontsize=8,
                    color=text or ('white' if c in WHITE_TEXT else INK))
        left += v


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

@_paper_style
def plot_land_cover(region, year=None, config=DEFAULT_CONFIG, filename=None):
    """The land of the region split into tree cover, grassland, cropland and other land, and its tree cover
    split into the tree categories, for one year."""
    year = _year(region, year)
    a = codes_ha(region.area, config, year, extent=region.extent)
    s = summarise(a)
    land, tree = s['Land (ha)'], s['Tree cover (ha)']
    parts = {'Tree cover': tree, 'Grassland': a[(a.index >= 30) & (a.index <= 39)].sum(),
             'Cropland': a[(a.index >= 40) & (a.index <= 49)].sum()}
    parts['Other'] = land - sum(parts.values())

    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    left = 0
    for name, ha in parts.items():
        v = _share(ha, land)
        ax.barh(1, v, left=left, color=LAND_COLOURS[name], height=0.46, edgecolor='white', linewidth=1.2)
        if v >= 8:
            label = name.replace(' ', '\n') if v < 20 else name
            ax.text(left + v / 2, 1, f'{label}\n{v:.0f}%', ha='center', va='center', fontsize=8,
                    color='white' if name == 'Tree cover' else INK)
        left += v
    _category_share_bar(ax, 0, 100 * a.reindex(CAT_ORDER, fill_value=0) / tree, height=0.46, text='white')
    # Lines from the tree cover of the upper bar to the ends of the lower bar
    ax.plot([0, 0], [0.77, 0.23], color=INK, lw=0.8)
    ax.plot([_share(tree, land), 100], [0.77, 0.23], color=INK, lw=0.8)
    for y, ha in ((1, land), (0, tree)):
        ax.text(101.5, y, f'{ha / 1e6:.1f} M ha' if ha >= 1e6 else fmt_area(ha), va='center', fontsize=9)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(['Farmland' if region.extent == '250m_nlum' else 'Land', 'Tree cover'], fontsize=9)
    ax.set_ylim(-0.27, 1.25)
    ax.set_xlim(0, 100)
    ax.set_xlabel('Share (%)')
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_title(f'{region.name}, {year}', loc='left')
    _category_legend(ax, loc='upper center', bbox_to_anchor=(0.5, -0.28))
    _save_or_show(fig, filename)


@_paper_style
def plot_extents(region, year=None, config=DEFAULT_CONFIG, filename=None):
    """The tree categories of one year and configuration at the 4 km and 250 m extents."""
    year = _year(region, year)
    fig, ax = plt.subplots(figsize=(6.4, 1.6))
    for yi, extent in zip([1, 0], ['4km_tiles', '250m_nlum']):
        a = codes_ha(region.area, config, year, extent=extent)
        s = summarise(a)
        cats = a.reindex(CAT_ORDER, fill_value=0)
        _category_share_bar(ax, yi, 100 * cats / cats.sum())
        ax.text(101.5, yi, f"{fmt_area(s['Tree cover (ha)'])} tree cover / {fmt_area(s['Land (ha)'])}",
                va='center', fontsize=8)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(['4 km computed extent', '250 m agricultural extent'])
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel('Share of tree cover (%)')
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_title(f'{region.name}, {year}', loc='left')
    _category_legend(ax, loc='upper center', bbox_to_anchor=(0.5, -0.38))
    _save_or_show(fig, filename)


def _axis_break(t):
    """The left limit and right ticks of an axis broken before the largest row, or None if it is not far enough
    from the other rows."""
    largest = t.max(axis=1).idxmax()
    left_max = t.drop(index=largest).values.max() * 1.12
    lo, hi = t.loc[largest].min(), t.loc[largest].max()
    ticks = MaxNLocator(4).tick_values(2 * lo - hi, 2 * hi - lo)
    return (left_max, ticks) if left_max > 0 and ticks[0] > 1.3 * left_max else None


@_paper_style
def plot_configurations(region, year=None, filename=None):
    """The area of each tree category in the less, default and more shelterbelts wind configurations of one year."""
    year = _year(region, year)
    t = _configuration_ha(region, year)
    scale, unit, ticks = _area_axis(t.values.max())
    t = t / scale
    n = len(t)
    # A dotted line and a gap below the first three categories
    gap = 0.38
    y = [n - 1 - i + (gap if i < 3 else 0) for i in range(n)]
    axis_break = _axis_break(t)

    # Axes placed in inches, so the legend sits the same distance below the axis for any number of rows
    height, bottom, top = 0.37 * (n + gap + 0.2), 0.75, 0.3
    fig = plt.figure(figsize=(6.4, height + bottom + top))
    y0, h = bottom / fig.get_figheight(), height / fig.get_figheight()
    if axis_break:
        axes = [fig.add_axes([0.24, y0, 0.43, h]), fig.add_axes([0.70, y0, 0.27, h])]
        axes[0].set_xlim(0, axis_break[0])
        axes[1].set_xlim(axis_break[1][0], axis_break[1][-1])
        axes[1].set_xticks(axis_break[1])
        axes[0].xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
        axes[1].spines['left'].set_visible(False)
        slash = dict(marker=[(-0.6, -1), (0.6, 1)], ms=9, ls='none', color=INK, mew=1, clip_on=False, zorder=5)
        axes[0].plot([1], [0], transform=axes[0].transAxes, **slash)
        axes[1].plot([0], [0], transform=axes[1].transAxes, **slash)
    else:
        axes = [fig.add_axes([0.24, y0, 0.73, h])]
        axes[0].set_xlim(0, t.values.max() * 1.12)
    for ax in axes:
        for yi, k in zip(y, t.index):
            v = t.loc[k]
            ax.barh(yi, v['default'], color=CAT_COLOURS[k], height=0.62)
            ax.plot(v['less'], yi, marker='o', ms=6, mfc='white', mec=INK, mew=1.2, ls='none', zorder=3)
            ax.plot(v['more'], yi, marker='D', ms=5.5, mfc=INK, mec=INK, ls='none', zorder=3)
        ax.axhline(n - 3 - 0.5 + gap / 2, color=INK, lw=1, ls=(0, (1, 2)))
        ax.set_ylim(-0.6, n - 0.4 + gap)
        ax.xaxis.set_major_formatter(ticks)
        ax.grid(axis='x')
        ax.set_axisbelow(True)
        ax.set_yticks([])
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([CAT_LABELS[k] for k in t.index], fontsize=9)
    axes[0].tick_params(axis='y', length=0)
    axes[0].set_title(f'Tree categories by configuration in {region.name}, {year}', loc='left')
    fig.text(0.605, 0.36 / fig.get_figheight(), f'Tree cover ({unit})', ha='center', va='center')
    handles = [Patch(facecolor=DEFAULT_BAR, label='Default'),
               Line2D([], [], marker='o', ms=6, mfc='white', mec=INK, mew=1.2, ls='none', label='Less shelterbelts'),
               Line2D([], [], marker='D', ms=5.5, mfc=INK, mec=INK, ls='none', label='More shelterbelts')]
    fig.legend(handles=handles, loc='upper center', ncol=3, bbox_to_anchor=(0.605, 0.22 / fig.get_figheight()))
    _save_or_show(fig, filename)


@_paper_style
def plot_years(region, config=DEFAULT_CONFIG, filename=None):
    """Tree cover in each year of one configuration, and the change in each tree category since the first year."""
    years = _year_ha(region, config)
    x, first = list(years.index), years.index[0]
    total = years.sum(axis=1)
    scale, unit, ticks = _area_axis(total.max())
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={'wspace': 0.42})
    ax.plot(x, total / scale, color=BLUE, lw=2, marker='o', ms=6, mec='white', mew=1, zorder=3,
            label='tree confidence ≥ 50')
    ax.set_ylim(0, total.max() / scale * 1.2)
    ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(ticks)
    ax.set_ylabel(f'Tree cover ({unit})')
    ax.set_title(f'(a) {region.name}', loc='left')
    ax.legend(loc='upper left', bbox_to_anchor=(-0.04, -0.2), handlelength=2.2)

    bx.axhline(0, color=MUTED, lw=0.8)
    lines = []
    for c in CAT_ORDER:
        if years.loc[first, c] > 0:
            change = (years[c] / years.loc[first, c] - 1) * 100
            line, = bx.plot(x, change, color=CAT_COLOURS[c], lw=2, marker='o', ms=4.5, mec='white', mew=0.8,
                            label=CAT_LABELS[c])
            lines.append((change.iloc[-1], line))
    # Legend in the order of the lines at the last year, top line first
    handles = [line for _, line in sorted(lines, key=lambda t: -t[0])]
    bx.legend(handles=handles, loc='upper left', bbox_to_anchor=(-0.04, -0.2), handlelength=2.2)
    bx.set_ylabel(f'Change since {first} (%)')
    bx.set_title('(b)', loc='left')
    for a in (ax, bx):
        a.set_xticks(x, [str(y) for y in x], rotation=45, ha='right', rotation_mode='anchor')
        a.grid(axis='y')
        a.set_axisbelow(True)
    _save_or_show(fig, filename)


@_paper_style
def plot_categories_by_region(region, year=None, n=None, min_land_ha=1e5, filename=None):
    """The tree categories of the default configuration in the region and its neighbours, for one year.

    For an LGA the comparison is every LGA in the same state with agricultural land, or only the n with the
    most tree cover plus the chosen one. For a state, or for Australia, it is every state and the ACT. For a
    bioregion or zone it is every bioregion or zone with at least min_land_ha of agricultural land. The chosen
    region is in bold.
    """
    year = _year(region, year)
    compare_set, totals = _region_totals(region, year)
    keep = _comparison(region, compare_set, totals, n, min_land_ha)
    n_rows = len(keep)
    scale, unit, ticks = _area_axis(totals.loc[keep, 'tree_ha'].max())
    # Heights in inches, so the legend sits the same distance above the bars for any number of rows
    height, bottom, top, between = (0.28 if n_rows <= 50 else 0.24) * (n_rows + 0.2), 0.6, 1.0, 0.95
    # The states are in two panels one above the other, and longer lists side by side to share their labels
    if compare_set == 'state':
        fig_height = 2 * height + between + bottom + top
        fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.4, fig_height),
                                     gridspec_kw={'hspace': between / height, 'bottom': bottom / fig_height,
                                                  'top': 1 - top / fig_height, 'left': 0.2, 'right': 0.97})
    else:
        fig_height = height + bottom + top
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, fig_height), sharey=True,
                                     gridspec_kw={'wspace': 0.06, 'bottom': bottom / fig_height,
                                                  'top': 1 - top / fig_height})
    y = list(range(n_rows))[::-1]
    for yi, k in zip(y, keep):
        r = totals.loc[k]
        shares = r[CAT_ORDER].astype(float).fillna(0)
        _category_share_bar(ax, yi, shares)
        left_ha = 0
        for c in CAT_ORDER:
            ha = r['tree_ha'] * shares[c] / 100 / scale
            bx.barh(yi, ha, left=left_ha, color=CAT_COLOURS[c], height=0.7, edgecolor='white', linewidth=0.25)
            left_ha += ha
        bx.text(left_ha, yi, f"  {fmt_area(r['tree_ha'], unit)} ({r['tree_pct']:.0f}% of land)", va='center',
                fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"Share of the {REGION_WORDS[compare_set]}'s tree cover (%)")
    bx.set_xlim(0, totals.loc[keep, 'tree_ha'].max() / scale * 1.45)
    bx.xaxis.set_major_formatter(ticks)
    bx.set_xlabel(f'Tree cover on {_land_name(region)} in {year} ({unit})')
    for a, letter in ((ax, 'a'), (bx, 'b')):
        a.set_yticks(y)
        a.set_yticklabels(totals.loc[keep, 'name'].replace(SHORT_NAMES))
        a.set_ylim(-0.6, n_rows - 0.4)
        for label, k in zip(a.get_yticklabels(), keep):
            if k == region.code:
                label.set_fontweight('bold')
        a.tick_params(axis='y', length=0)
        a.spines['left'].set_visible(False)
        a.text(0.0, 1 + 0.06 / height, f'({letter})', transform=a.transAxes, ha='left', va='bottom', fontsize=9)
    if compare_set != 'state':
        bx.tick_params(axis='y', labelleft=False)
    _category_legend(ax, loc='lower center', bbox_to_anchor=(0.42 if compare_set == 'state' else 1.03,
                                                             1 + 0.25 / height))
    _save_or_show(fig, filename)


@_paper_style
def plot_opportunities(region, filename=None):
    """The length of hydroline and road by what is within 10 m, and the area of existing trees and of grassland
    or cropland within 10 to 50 m, for the default configuration."""
    length, area = _opportunities(region)
    widest, longest = area[['existing', DISTANCES[-1]]].sum(axis=1).max(), length.sum(axis=1).max()
    if longest == 0:
        print(f'Planting opportunities skipped: no hydrolines or roads in {region.name}')
        return
    scale, unit, ticks = _area_axis(widest)
    area, widest = area / scale, widest / scale
    km_scale, km_unit = (1e3, 'thousand km') if longest >= 1e4 else (1, 'km')
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.4, 3.75), gridspec_kw={'hspace': 1.05, 'left': 0.14, 'right': 0.97})
    for y, k in ((1, 'hydroline'), (0, 'road')):
        colours = FEATURE_COLOURS[k]
        left = 0
        for c, colour in zip(LINE_CLASSES, colours[:2] + [OTHER_COLOUR]):
            ax.barh(y, length.loc[k, c] / km_scale, left=left, color=colour, height=0.66)
            left += length.loc[k, c] / km_scale
        ends = area.loc[k, 'existing'] + area.loc[k, DISTANCES]
        left = area.loc[k, 'existing']
        bx.barh(y, left, color=colours[0], height=0.56)
        for d, colour in zip(DISTANCES, colours[1:]):
            bx.barh(y, ends[d] - left, left=left, color=colour, height=0.56, edgecolor='white', linewidth=0.6)
            left = ends[d]
        # Label the distances from the right, without those that would overlap
        shown = DISTANCES[-1:]
        for d in DISTANCES[-2::-1]:
            if ends[shown[0]] - ends[d] > 0.045 * widest:
                shown = [d] + shown
        for d in shown:
            bx.text(ends[d], y + 0.3, f'{d} m' if d == shown[0] else d, ha='center', va='bottom', fontsize=8)
    ax.set_xlim(0, longest / km_scale * 1.04)
    bx.set_xlim(0, widest * 1.05)
    ax.set_ylim(-0.45, 1.45)
    bx.set_ylim(-0.4, 1.72)
    ax.set_title(f'(a) {region.name}, {_year(region)}', loc='left')
    bx.set_title('(b)', loc='left')
    ax.set_xlabel(f'Length ({km_unit})')
    bx.set_xlabel(f'Area ({unit})')
    for a in (ax, bx):
        a.set_yticks([1, 0])
        a.set_yticklabels([label for label, _ in FEATURES.values()], fontsize=9)
        a.xaxis.set_major_formatter(ticks if a is bx else FuncFormatter(lambda x, _: f'{x:,.0f}'))
        a.tick_params(axis='y', length=0)
        a.spines['left'].set_visible(False)
        a.grid(axis='x')
        a.set_axisbelow(True)
    handles = [Patch(facecolor=c, label=name.capitalize()) for name, c in
               zip(LINE_CLASSES, ['#6f7a6c', '#9aa298', OTHER_COLOUR])]
    fig.legend(handles=handles, loc='center', ncol=3, bbox_to_anchor=(0.555, 0.48))
    _save_or_show(fig, filename)


def _read_boundaries(region_set, boundary_dir):
    """The boundaries of a region set in Australian Albers with a region_code column, or None if there is no file."""
    import geopandas as gpd
    files, column = BOUNDARY_FILES[region_set]
    path = next((Path(boundary_dir) / f for f in files if (Path(boundary_dir) / f).exists()), None)
    if path is None:
        return None
    g = gpd.read_file(path)
    g = g[g.geometry.notna()].to_crs('EPSG:3577')
    g['region_code'] = g[column].astype(str)
    g['geometry'] = g.geometry.simplify(200 if region_set == 'lga' else 1000)
    return g


@_paper_style
def plot_map(region, measure=18, boundary_dir='.', year=None, min_land_ha=None, filename=None):
    """A map of the regions coloured by the share of their agricultural land covered by one tree category.

    Parameters
    ----------
    region : Region
        From load_region. For an LGA the map shows the LGAs of its state, for Australia the states.
    measure : int or str
        A tree category code, or 'tree_pct' for all tree cover
    boundary_dir : str or Path
        The folder of the boundary files in BOUNDARY_FILES (the region sets of the README).
        The map is skipped if geopandas or the file is missing, and the GRDC zones are outlined if theirs is there.
    year : int, optional
        The year of the default configuration to map. Default: the latest year of the record.
    min_land_ha : float, optional
        Regions with less agricultural land are grey. Default 1e4 ha for LGAs and 1e5 ha otherwise.
    filename : str, optional
        If provided, save the figure to this path
    """
    year = _year(region, year)
    compare_set, totals = _region_totals(region, year)
    try:
        g = _read_boundaries(compare_set, boundary_dir)
    except ImportError as e:
        print(f'Map skipped: {e}')
        return
    if g is None:
        print(f'Map skipped: no {Path(boundary_dir) / BOUNDARY_FILES[compare_set][0][0]}')
        return
    if min_land_ha is None:
        min_land_ha = 1e4 if compare_set == 'lga' else 1e5
    if compare_set == 'lga':
        g = g[g['STE_NAME21'] == region.state]
    g = g.merge(totals, left_on='region_code', right_index=True, how='left')
    shown = g['land_ha'] >= min_land_ha
    g['v'] = g['tree_pct'] if measure == 'tree_pct' else g[measure].fillna(0) * g['tree_pct'] / 100

    # The colour steps of the paper's map of Linear Patches, multiplied to reach the largest value
    factor = next((f for f in (1, 2, 5, 10) if g.loc[shown, 'v'].max() <= MAP_STEPS[-1] * f), 20)
    steps = [s * factor for s in MAP_STEPS]
    cmap = ListedColormap(MAP_COLOURS[:-1]).with_extremes(over=MAP_COLOURS[-1])
    norm = BoundaryNorm(steps, cmap.N)

    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    states = _read_boundaries('state', boundary_dir) if compare_set in ('ibra', 'grdc') else None
    if states is not None:
        states.plot(ax=ax, color=MAP_LAND, edgecolor=MAP_BORDER, linewidth=0.5)
    if (~shown).any():
        g[~shown].plot(ax=ax, color=MAP_LAND, edgecolor=MAP_BORDER, linewidth=0.3)
    g[shown].plot(ax=ax, column='v', cmap=cmap, norm=norm, edgecolor=MAP_BORDER, linewidth=0.3)
    zones = _read_boundaries('grdc', boundary_dir)
    if zones is not None:
        zones = zones[~zones['region_code'].isin(ZONES_LEFT_OUT)]
        zones.boundary.clip(g.dissolve().geometry.iloc[0]).plot(ax=ax, color=MAP_ZONE, linewidth=1)
    chosen = g[g['region_code'] == region.code]
    if len(chosen):
        chosen.boundary.plot(ax=ax, color='black', linewidth=1.6)
    # Zoom to the regions with agricultural land and to the mainland, which leaves out the offshore islands
    area = g[g['land_ha'] > 0] if states is None else states[states['region_code'].astype(int) <= 8]
    xmin, ymin, xmax, ymax = area.total_bounds
    xmax = min(xmax, MAINLAND_XMAX)
    pad = 0.03 * max(xmax - xmin, ymax - ymin)
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_axis_off()
    ax.set_title(f"{CAT_LABELS.get(measure, 'Tree cover')}, {year}", loc='left')
    handles = [Line2D([], [], color='black', lw=1.6, label=region.name)] if len(chosen) else []
    if zones is not None:
        handles.append(Line2D([], [], color=MAP_ZONE, lw=1, label='GRDC agro-ecological zone'))
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation='horizontal', extend='max',
                      extendfrac=0.05, fraction=0.04, pad=0.02 + 0.05 * bool(handles), shrink=0.55, ticks=steps,
                      format=FuncFormatter(lambda x, _: f'{x:g}'))
    if handles:
        cb.ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.1), ncol=2)
    cb.set_label(f'Share of {_land_name(region)} (%)')
    cb.outline.set_visible(False)
    _save_or_show(fig, filename)
