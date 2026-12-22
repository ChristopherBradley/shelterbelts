"""Charts and tables for one region, from the Zenodo area statistics record of the Sentinel-2 U-Net layers.

The record gives the area of each raster code (``area_<set>.csv``) and the tree group statistics
(``patch_<set>.csv``) of Australia, each state and territory, IBRA 7 bioregion, GRDC agro-ecological zone
and local government area, for each year and configuration in the record. ``load_region`` reads the rows of
one region, and each ``plot_*`` or ``*_table`` function draws one chart or table from them. Functions that
show a single year use the latest year of the record unless ``year`` is given. Only pandas and matplotlib
are needed, plus geopandas for ``plot_map``.
"""

import functools
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter


# The colours embedded in the released GeoTIFFs, so a category looks the same here, in the paper and in QGIS
CAT_LABELS = {11: 'Scattered Trees', 12: 'Patch Core', 13: 'Patch Edge', 15: 'Trees in Gullies',
              17: 'Trees next to Roads', 18: 'Linear Patches', 19: 'Non-linear Patches'}
CAT_RGB = {11: (122, 82, 0), 12: (8, 79, 0), 13: (14, 138, 0), 15: (29, 153, 105), 17: (129, 146, 124),
           18: (190, 160, 60), 19: (165, 195, 45)}
CAT_COLOURS = {k: '#%02x%02x%02x' % v for k, v in CAT_RGB.items()}

# The order of the categories in the charts, from the most to the least manageable category
CAT_ORDER = [18, 17, 15, 11, 13, 12, 19]
WHITE_TEXT = (11, 12, 13, 15)

# Codes 15 and 17 of the opportunities layer
OPPORTUNITY_LABELS = {15: 'Next to hydrolines', 17: 'Next to roads'}

PRODUCT = 'unet'
DEFAULT_CONFIG = 'default_windmethod'
# Every configuration the record can hold, in the order of the summary table
CONFIG_LABELS = {'default_windmethod': 'Default', 'less_windmethod': 'Less shelterbelts',
                 'more_windmethod': 'More shelterbelts', 'default_percentmethod': 'Default with the density rule',
                 'less_percentmethod': 'Less shelterbelts with the density rule',
                 'more_percentmethod': 'More shelterbelts with the density rule'}
REGION_WORDS = {'state': 'state', 'ibra': 'bioregion', 'grdc': 'zone', 'lga': 'LGA'}

# Boundary file and the column that matches region_code, for each region set (the region sets of the README)
BOUNDARY_FILES = {
    'state': ('STE_2021_AUST_GDA2020.shp', 'STE_CODE21'),
    'ibra': ('ibra7_regions.gpkg', 'REG_CODE_7'),
    'grdc': ('grdc_regions.gpkg', 'AEZ'),
    'lga': ('LGA_2025_AUST_GDA2020.zip', 'LGA_CODE25'),
}

INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e3e3df'
DEFAULT_BAR, BLUE = '#b8b8b2', '#2a78d6'

PAPER_STYLE = {
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': MUTED,
    'xtick.color': MUTED, 'ytick.color': MUTED,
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
    """Read area_<set>.csv or patch_<set>.csv, keeping the region and category codes as text."""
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
    """The year to show: the given one, or the latest year of the region's rows."""
    return int(region.area['year'].max()) if year is None else int(year)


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
        'Farmland sheltered (%)': _share(grass_sh + crop_sh, grass + crop),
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


# The codes, labels and axis text of each layer in plot_configurations
_CONFIG_LAYERS = {
    'shelter_categories': (CAT_ORDER, CAT_LABELS, 'Tree cover', 'Tree categories by configuration'),
    'opportunities': ([15, 17], OPPORTUNITY_LABELS, 'Grassland and cropland without trees', 'Planting opportunities'),
}


def _configuration_ha(region, layer, year):
    """Area (ha) of the codes of a layer in the less, default and more shelterbelts wind configurations."""
    values = _CONFIG_LAYERS[layer][0]
    return pd.DataFrame({lvl: codes_ha(region.area, f'{lvl}_windmethod', year, layer, region.extent)
                         .reindex(values, fill_value=0) for lvl in ('less', 'default', 'more')}).rename_axis(None)


def configuration_table(region, layer='shelter_categories', year=None):
    """The areas of plot_configurations, in thousand ha."""
    labels = _CONFIG_LAYERS[layer][1]
    t = _configuration_ha(region, layer, _year(region, year))
    return (t.rename(index=labels) / 1e3).round(2).add_suffix(' (thousand ha)')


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


def _comparison(region, compare_set, totals, n=15, min_land_ha=1e5):
    """Codes of the regions to compare with the chosen one, largest tree cover first."""
    if compare_set == 'lga':
        regions = region.regions
        same_state = regions.loc[(regions['region_set'] == 'lga') & (regions['state'] == region.state), 'region_code']
        keep = totals[totals.index.isin(same_state)]['tree_ha'].nlargest(n).index.tolist()
    else:
        keep = totals[totals['land_ha'] >= (0 if compare_set == 'state' else min_land_ha)].index.tolist()
    if region.code in totals.index and region.code not in keep:
        keep.append(region.code)
    return sorted(keep, key=lambda k: -totals.loc[k, 'tree_ha'])


# The rows of group_table. Together the six categories make up all groups.
GROUP_ROWS = [('18', 'Linear Patches'), ('17', 'Trees next to Roads'), ('15', 'Trees in Gullies'),
              ('12', 'Patch Core'), ('13', 'Patch Edge'), ('19', 'Non-linear Patches'), ('all', 'All groups')]


def group_table(region, year=None, config=DEFAULT_CONFIG):
    """The tree groups of one region, for one year and wind configuration.

    There is no national group table, so for Australia the counts and totals are the sums of the
    state rows, and the medians are left empty.
    """
    p = read_table('patch', 'state' if region.region_set == 'national' else region.region_set, region.data_dir)
    p = p[(p['product'] == PRODUCT) & (p['config'] == config) & (p['year'] == _year(region, year))
          & (p['extent'] == region.extent)]
    if region.region_set != 'national':
        p = p[p['region_code'] == region.code]
    sums = ['n_groups', 'area_ha_sum', 'centreline_length_m_sum']
    medians = ['area_ha_median', 'centreline_length_m_median', 'skeleton_width_m_median']
    if p['region_code'].nunique() > 1:
        p = p.groupby('category')[sums].sum().reindex(columns=sums + medians)
    else:
        p = p.set_index('category')
    p = p.reindex([c for c, _ in GROUP_ROWS])
    table = pd.DataFrame({
        'Category': [label for _, label in GROUP_ROWS],
        'Groups': p['n_groups'].fillna(0).astype(int).values,
        'Total area (ha)': p['area_ha_sum'].values,
        'Median area (ha)': p['area_ha_median'].values,
        'Centreline length (km)': p['centreline_length_m_sum'].values / 1000,
        'Median length (m)': p['centreline_length_m_median'].values,
        'Median width (m)': p['skeleton_width_m_median'].values,
    }).set_index('Category')
    return table.style.format({'Groups': '{:,}', 'Total area (ha)': '{:,.0f}', 'Median area (ha)': '{:.2f}',
                               'Centreline length (km)': '{:,.0f}', 'Median length (m)': '{:.0f}',
                               'Median width (m)': '{:.0f}'}, na_rep='')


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


def fmt_area(ha):
    """An area as text, in M ha from one million hectares up."""
    return f'{ha / 1e6:.2f} M ha' if ha >= 1e6 else f'{ha:,.0f} ha'


def _area_axis(max_ha):
    """Scale, unit and tick format for an axis of hectares."""
    if max_ha >= 1e6:
        return 1e6, 'M ha', FuncFormatter(lambda x, _: f'{x:g}')
    return 1, 'ha', FuncFormatter(lambda x, _: f'{x:,.0f}')


def _rowwise(handles, ncol):
    """Order legend entries so each row of an ncol legend reads left to right."""
    return [h for j in range(ncol) for h in handles[j::ncol]]


def _category_legend_handles():
    return _rowwise([Patch(facecolor=CAT_COLOURS[c], label=CAT_LABELS[c]) for c in CAT_ORDER], 4)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

@_paper_style
def plot_extents(region, year=None, config=DEFAULT_CONFIG, filename=None):
    """The tree categories of one year and configuration at the 4 km and 250 m extents."""
    year = _year(region, year)
    fig, ax = plt.subplots(figsize=(8.5, 1.9))
    for yi, extent in zip([1, 0], ['4km_tiles', '250m_nlum']):
        a = codes_ha(region.area, config, year, extent=extent)
        s = summarise(a)
        cats = a.reindex(CAT_ORDER, fill_value=0)
        left = 0
        for c in CAT_ORDER:
            v = _share(cats[c], cats.sum())
            ax.barh(yi, v, left=left, color=CAT_COLOURS[c], height=0.62, edgecolor='white', linewidth=1.2)
            if v >= 5:
                ax.text(left + v / 2, yi, f'{v:.0f}', ha='center', va='center', fontsize=7.5,
                        color='white' if c in WHITE_TEXT else INK)
            left += v
        ax.text(101.5, yi, f"{fmt_area(s['Tree cover (ha)'])} tree cover / {fmt_area(s['Land (ha)'])}",
                va='center', fontsize=8)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(['4 km computed extent', '250 m agricultural extent'])
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel('Share of tree cover (%)')
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_title(f'Tree cover at two extents in {region.name}, {year}', loc='left')
    ax.legend(handles=_category_legend_handles(), loc='upper center', bbox_to_anchor=(0.5, -0.38), ncol=4,
              handlelength=1.2, columnspacing=1.1)
    _save_or_show(fig, filename)


@_paper_style
def plot_configurations(region, layer='shelter_categories', year=None, filename=None):
    """The area of each tree category (layer 'shelter_categories') or planting opportunity (layer
    'opportunities') in the less, default and more shelterbelts wind configurations of one year."""
    _, labels, xlabel, title = _CONFIG_LAYERS[layer]
    year = _year(region, year)
    t = _configuration_ha(region, layer, year)
    scale, unit, ticks = _area_axis(t.values.max())
    n = len(t)
    # Axes placed in inches, so the legend sits the same distance below the axis for any number of rows
    height, bottom, top = 0.39 * (n + 0.2), 0.6, 0.35
    fig = plt.figure(figsize=(8, height + bottom + top))
    ax = fig.add_axes([0.2, bottom / fig.get_figheight(), 0.75, height / fig.get_figheight()])
    for i, k in enumerate(t.index):
        yi = n - 1 - i
        v = t.loc[k] / scale
        ax.barh(yi, v['default'], color=CAT_COLOURS[k], height=0.62)
        ax.plot(v['less'], yi, marker='o', ms=6, mfc='white', mec=INK, mew=1.2, ls='none', zorder=3)
        ax.plot(v['more'], yi, marker='D', ms=5.5, mfc=INK, mec=INK, ls='none', zorder=3)
    ax.set_yticks(range(n))
    ax.set_yticklabels([labels[k] for k in t.index][::-1])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, t.values.max() / scale * 1.12)
    ax.xaxis.set_major_formatter(ticks)
    ax.grid(axis='x')
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel(f'{xlabel} ({unit})')
    ax.set_title(f'{title} in {region.name}, {year}', loc='left')
    handles = [Patch(facecolor=DEFAULT_BAR, label='Default'),
               Line2D([], [], marker='o', ms=6, mfc='white', mec=INK, mew=1.2, ls='none', label='Less shelterbelts'),
               Line2D([], [], marker='D', ms=5.5, mfc=INK, mec=INK, ls='none', label='More shelterbelts')]
    fig.legend(handles=handles, loc='upper center', ncol=3, bbox_to_anchor=(0.575, 0.1 / fig.get_figheight()))
    _save_or_show(fig, filename)


@_paper_style
def plot_years(region, config=DEFAULT_CONFIG, filename=None):
    """Tree cover in each year of one configuration, and the change in each tree category since the first year."""
    years = _year_ha(region, config)
    x, first = list(years.index), years.index[0]
    total = years.sum(axis=1)
    scale, unit, ticks = _area_axis(total.max())
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw={'width_ratios': [1, 1.25], 'wspace': 0.45})
    ax.plot(x, total / scale, color=BLUE, lw=2, marker='o', ms=5, mec='white', mew=1, zorder=3)
    ax.set_ylim(0, total.max() / scale * 1.3)
    ax.yaxis.set_major_formatter(ticks)
    ax.set_ylabel(f'Tree cover ({unit})')
    ax.set_title(f'(a) Tree cover in {region.name}', loc='left')

    bx.axhline(0, color=MUTED, lw=0.8)
    lines = []
    for c in CAT_ORDER:
        if years.loc[first, c] > 0:
            change = (years[c] / years.loc[first, c] - 1) * 100
            line, = bx.plot(x, change, color=CAT_COLOURS[c], lw=2, marker='o', ms=4, mec='white', mew=0.8,
                            label=CAT_LABELS[c])
            lines.append((change.iloc[-1], line))
    # Legend in the order of the lines at the last year, top line first
    handles = [line for _, line in sorted(lines, key=lambda t: -t[0])]
    bx.legend(handles=handles, loc='center left', bbox_to_anchor=(1.0, 0.5), handlelength=1.8, labelspacing=0.75)
    bx.set_ylabel(f'Change in area since {first} (%)')
    bx.set_title(f'(b) Change in each tree category since {first}', loc='left')
    for a in (ax, bx):
        a.set_xticks(x)
        a.set_xticklabels([str(y) for y in x], rotation=45)
        a.grid(axis='y')
        a.set_axisbelow(True)
    _save_or_show(fig, filename)


@_paper_style
def plot_categories_by_region(region, year=None, n=15, min_land_ha=1e5, filename=None):
    """The tree categories of the default configuration in the region and its neighbours, for one year.

    For an LGA the comparison is the n LGAs with the most tree cover in the same state, plus the chosen one.
    For a state, or for Australia, it is every state and territory. For a bioregion or zone it is every
    bioregion or zone with at least min_land_ha of agricultural land. The chosen region is in bold.
    """
    year = _year(region, year)
    compare_set, totals = _region_totals(region, year)
    keep = _comparison(region, compare_set, totals, n, min_land_ha)
    n_rows = len(keep)
    scale, unit, ticks = _area_axis(totals.loc[keep, 'tree_ha'].max())
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 0.42 * n_rows + 0.9), sharey=True,
                                 gridspec_kw={'wspace': 0.06})
    y = list(range(n_rows))[::-1]
    for yi, k in zip(y, keep):
        r = totals.loc[k]
        left = left_ha = 0
        for c in CAT_ORDER:
            v = r[c] if r['tree_ha'] > 0 else 0
            ax.barh(yi, v, left=left, color=CAT_COLOURS[c], height=0.62, edgecolor='white', linewidth=1.2)
            if v >= 5:
                ax.text(left + v / 2, yi, f'{v:.0f}', ha='center', va='center', fontsize=7.5,
                        color='white' if c in WHITE_TEXT else INK)
            left += v
            ha = r['tree_ha'] * v / 100 / scale
            bx.barh(yi, ha, left=left_ha, color=CAT_COLOURS[c], height=0.62, edgecolor='white', linewidth=0.25)
            left_ha += ha
        bx.text(left_ha, yi, f"  {fmt_area(r['tree_ha'])} ({r['tree_pct']:.0f}% of land)", va='center', fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(totals.loc[keep, 'name'])
    for label, k in zip(ax.get_yticklabels(), keep):
        if k == region.code:
            label.set_fontweight('bold')
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"Share of the {REGION_WORDS[compare_set]}'s tree cover (%)")
    bx.set_xlim(0, totals.loc[keep, 'tree_ha'].max() / scale * 1.45)
    bx.xaxis.set_major_formatter(ticks)
    bx.set_xlabel(f'Tree cover in {year} ({unit})')
    for a, letter in ((ax, 'a'), (bx, 'b')):
        a.tick_params(axis='y', length=0)
        a.spines['left'].set_visible(False)
        a.text(0.0, 1.01, f'({letter})', transform=a.transAxes, ha='left', va='bottom', fontsize=9)
    ax.legend(handles=_category_legend_handles(), loc='lower center', bbox_to_anchor=(1.03, 1.06), ncol=4,
              handlelength=1.2, columnspacing=1.4)
    _save_or_show(fig, filename)


@_paper_style
def plot_map(region, measure=18, boundary_dir='.', year=None, min_land_ha=None, filename=None):
    """A map of the regions coloured by one tree category's share of their tree cover, in one year.

    Parameters
    ----------
    region : Region
        From load_region. For an LGA the map shows the LGAs of its state, for Australia the states.
    measure : int or str
        A tree category code (its share of tree cover), or 'tree_pct' for tree cover as a share of agricultural land
    boundary_dir : str or Path
        The folder of the boundary files in BOUNDARY_FILES (the region sets of the README).
        The map is skipped if geopandas or the file is missing.
    year : int, optional
        The year of the default configuration to map. Default: the latest year of the record.
    min_land_ha : float, optional
        Regions with less agricultural land are grey. Default 1e4 ha for LGAs and 1e5 ha otherwise.
    filename : str, optional
        If provided, save the figure to this path
    """
    try:
        import geopandas as gpd
    except ImportError as e:
        print(f'Map skipped: {e}')
        return
    compare_set, totals = _region_totals(region, year)
    file, column = BOUNDARY_FILES[compare_set]
    path = Path(boundary_dir) / file
    if not path.exists():
        print(f'Map skipped: no {path}')
        return
    if min_land_ha is None:
        min_land_ha = 1e4 if compare_set == 'lga' else 1e5

    g = gpd.read_file(path)
    g = g[g.geometry.notna()].to_crs('EPSG:3577')
    g['region_code'] = g[column].astype(str)
    if compare_set == 'lga':
        g = g[g['STE_NAME21'] == region.state]
    g['geometry'] = g.geometry.simplify(200 if compare_set == 'lga' else 1000)
    g = g.merge(totals, left_on='region_code', right_index=True, how='left')
    shown = g['land_ha'] >= min_land_ha
    g['v'] = g[measure].where(shown)

    colour = CAT_COLOURS[measure] if measure in CAT_COLOURS else '#3f7f36'
    dark = tuple(0.45 * x for x in to_rgb(colour))
    cmap = LinearSegmentedColormap.from_list('measure', ['#f7f5ec', colour, dark])
    norm = Normalize(0, max(1, g['v'].max()))
    label = f'{CAT_LABELS[measure]} (% of tree cover)' if measure in CAT_LABELS else 'Tree cover (% of land)'

    fig, ax = plt.subplots(figsize=(7, 6))
    g[~shown].plot(ax=ax, color='#c9c9c4', edgecolor='white', linewidth=0.3)
    g[shown].plot(ax=ax, column='v', cmap=cmap, norm=norm, edgecolor='white', linewidth=0.3)
    if region.code in set(g['region_code']):
        g[g['region_code'] == region.code].boundary.plot(ax=ax, color=INK, linewidth=1.0)
    # Zoom to the regions with agricultural land, which leaves out the offshore territories
    xmin, ymin, xmax, ymax = g[g['land_ha'] > 0].total_bounds
    pad = 0.03 * max(xmax - xmin, ymax - ymin)
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_axis_off()
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation='horizontal',
                      fraction=0.04, pad=0.02, shrink=0.5)
    cb.set_label(label)
    cb.outline.set_visible(False)
    _save_or_show(fig, filename)
