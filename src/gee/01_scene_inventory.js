/**
 * 01_scene_inventory.js
 * Project: Riyadh Surface Urban Heat, 1990-2025 (E:\Projects\Surface_Urban_Heat)
 * Phase 1, task 1.3: how many usable summer (June-August) Landsat observations exist per year?
 *
 * Outputs (Google Drive folder Riyadh_SUHI):
 *   01_scene_inventory_scenes.csv  one row per scene: sensor, date, path/row, overpass time,
 *                                   cloud cover, AOI footprint and clear fraction, SLC-off flag
 *   01_scene_inventory_years.csv   one row per year: scene counts per sensor and the number of clear
 *                                   observations per pixel over the AOI (min, 5th percentile, mean,
 *                                   share of AOI with >= 1 and >= 3 clear observations)
 * Parameters mirror src/config.yaml. Change them there first, then here.
 */

// ---------------- Parameters (from src/config.yaml) ----------------
var aoi = ee.FeatureCollection('projects/ee-shahidusmaninfo/assets/Riyadh_city');
var geom = aoi.geometry();
var CRS = 'EPSG:32638';          // crs.working
var SCENE_SCALE = 300;           // coarse scale for per-scene fractions (speed)
var YEAR_SCALE = 90;             // scale for per-pixel observation counts
var START_YEAR = 1989;   // includes the 1989 epoch (D-16)
var END_YEAR = 2025;
var START_MONTH = 6, END_MONTH = 8;
var SLC_OFF = ee.Date('2003-06-01');   // Landsat 7 scan line corrector failed 31 May 2003
var DRIVE_FOLDER = 'Riyadh_SUHI';

var SENSORS = {
  L5: 'LANDSAT/LT05/C02/T1_L2',
  L7: 'LANDSAT/LE07/C02/T1_L2',
  L8: 'LANDSAT/LC08/C02/T1_L2',
  L9: 'LANDSAT/LC09/C02/T1_L2'
};

// ---------------- Collections ----------------
function summer(id, name) {
  return ee.ImageCollection(id)
    .filterBounds(geom)
    .filter(ee.Filter.calendarRange(START_YEAR, END_YEAR, 'year'))
    .filter(ee.Filter.calendarRange(START_MONTH, END_MONTH, 'month'))
    .select(['QA_PIXEL', 'QA_RADSAT'])
    .map(function (img) {
      var date = img.date();
      var slcOff = (name === 'L7') ? date.difference(SLC_OFF, 'day').gte(0) : ee.Number(0);
      return img.set({sensor: name, year: date.get('year'), slc_off: slcOff});
    });
}

var all = summer(SENSORS.L5, 'L5')
  .merge(summer(SENSORS.L7, 'L7'))
  .merge(summer(SENSORS.L8, 'L8'))
  .merge(summer(SENSORS.L9, 'L9'));

// Clear mask, v2 (D-18): QA_PIXEL bits 0-4 only (fill, dilated cloud, cirrus, cloud, shadow = 31).
// QA_RADSAT is NOT used here: 01b showed Landsat 5 Band 5 (SWIR1) saturates on ~25% of the AOI in
// cloud-free scenes, and LST only needs the thermal band, whose saturation bit is ~0 everywhere.
// Outside the footprint (and in SLC-off gaps) = 0.
function clearMask(img) {
  var qa = img.select('QA_PIXEL');
  return qa.bitwiseAnd(31).eq(0).unmask(0).rename('clear').toUint8();
}

// ---------------- Per-scene table ----------------
var scenes = all.map(function (img) {
  var clear = clearMask(img);
  var foot = img.select('QA_PIXEL').gte(0).unmask(0).rename('foot');
  var stats = clear.addBands(foot).reduceRegion({
    reducer: ee.Reducer.mean(), geometry: geom, scale: SCENE_SCALE, crs: CRS,
    maxPixels: 1e10, tileScale: 4
  });
  return ee.Feature(null, {
    scene_id: img.get('LANDSAT_PRODUCT_ID'),
    sensor: img.get('sensor'),
    date: img.date().format('YYYY-MM-dd'),
    year: img.get('year'),
    wrs_path: img.get('WRS_PATH'),
    wrs_row: img.get('WRS_ROW'),
    scene_center_time_utc: img.get('SCENE_CENTER_TIME'),
    cloud_cover_scene: img.get('CLOUD_COVER'),
    aoi_footprint_frac: stats.get('foot'),
    aoi_clear_frac: stats.get('clear'),
    slc_off: img.get('slc_off')
  });
});

// ---------------- Per-year summary ----------------
var years = ee.List.sequence(START_YEAR, END_YEAR);
var yearly = ee.FeatureCollection(years.map(function (y) {
  y = ee.Number(y).int();
  var yc = all.filter(ee.Filter.eq('year', y));
  var n = yc.size();
  var count = ee.Image(ee.Algorithms.If(
      n.gt(0), yc.map(clearMask).sum(), ee.Image.constant(0))).rename('n').clip(geom);
  var stats = count.reduceRegion({
    reducer: ee.Reducer.min()
      .combine(ee.Reducer.mean(), '', true)
      .combine(ee.Reducer.percentile([5]), '', true),
    geometry: geom, scale: YEAR_SCALE, crs: CRS, maxPixels: 1e10, tileScale: 4
  });
  var share = count.gte(1).rename('ge1').addBands(count.gte(3).rename('ge3')).reduceRegion({
    reducer: ee.Reducer.mean(), geometry: geom, scale: YEAR_SCALE, crs: CRS,
    maxPixels: 1e10, tileScale: 4
  });
  return ee.Feature(null, {
    year: y,
    n_scenes: n,
    n_L5: yc.filter(ee.Filter.eq('sensor', 'L5')).size(),
    n_L7_slc_on: yc.filter(ee.Filter.eq('sensor', 'L7')).filter(ee.Filter.eq('slc_off', 0)).size(),
    n_L7_slc_off: yc.filter(ee.Filter.eq('sensor', 'L7')).filter(ee.Filter.eq('slc_off', 1)).size(),
    n_L8: yc.filter(ee.Filter.eq('sensor', 'L8')).size(),
    n_L9: yc.filter(ee.Filter.eq('sensor', 'L9')).size(),
    obs_min: stats.get('n_min'),
    obs_p5: stats.get('n_p5'),
    obs_mean: stats.get('n_mean'),
    aoi_share_ge1: share.get('ge1'),
    aoi_share_ge3: share.get('ge3')
  });
}));

// ---------------- Inspect ----------------
Map.centerObject(aoi, 9);
Map.addLayer(aoi.style({color: 'red', fillColor: '00000000'}), {}, 'Riyadh_city');
print('Summer scenes intersecting AOI, 1990-2025:', all.size());
print('Year summary (first 5):', yearly.limit(5));
print(ui.Chart.feature.byFeature(yearly, 'year', ['n_L5', 'n_L7_slc_on', 'n_L7_slc_off', 'n_L8', 'n_L9'])
  .setChartType('ColumnChart')
  .setOptions({title: 'Summer Landsat scenes per year over Riyadh', isStacked: true,
               hAxis: {title: 'Year', format: '####'}, vAxis: {title: 'Scenes'}}));
print(ui.Chart.feature.byFeature(yearly, 'year', ['obs_p5', 'obs_mean'])
  .setOptions({title: 'Clear observations per pixel (5th percentile and mean)',
               hAxis: {title: 'Year', format: '####'}, vAxis: {title: 'Clear observations'}}));

// ---------------- Export ----------------
Export.table.toDrive({
  collection: scenes, description: '01_scene_inventory_scenes', folder: DRIVE_FOLDER,
  fileNamePrefix: '01_scene_inventory_scenes', fileFormat: 'CSV',
  selectors: ['scene_id', 'sensor', 'date', 'year', 'wrs_path', 'wrs_row', 'scene_center_time_utc',
              'cloud_cover_scene', 'aoi_footprint_frac', 'aoi_clear_frac', 'slc_off']
});
Export.table.toDrive({
  collection: yearly, description: '01_scene_inventory_years', folder: DRIVE_FOLDER,
  fileNamePrefix: '01_scene_inventory_years', fileFormat: 'CSV',
  selectors: ['year', 'n_scenes', 'n_L5', 'n_L7_slc_on', 'n_L7_slc_off', 'n_L8', 'n_L9',
              'obs_min', 'obs_p5', 'obs_mean', 'aoi_share_ge1', 'aoi_share_ge3']
});
