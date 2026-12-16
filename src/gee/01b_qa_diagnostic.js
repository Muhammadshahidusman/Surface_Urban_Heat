/**
 * 01b_qa_diagnostic.js
 * Project: Riyadh Surface Urban Heat, 1990-2025
 * Why: in 01_scene_inventory, scenes with ~0% cloud still showed only 30-70% of the AOI as "clear".
 * This script finds which QA flag removes those pixels, for near-cloud-free scenes only
 * (CLOUD_COVER <= 1), so the mask can be corrected before any composite is built.
 *
 * Output: Drive/Riyadh_SUHI/01b_qa_diagnostic.csv, one row per scene with the share of the scene
 * footprint (inside the AOI) flagged by each QA_PIXEL bit and each QA_RADSAT bit.
 */

var aoi = ee.FeatureCollection('projects/ee-shahidusmaninfo/assets/Riyadh_city');
var geom = aoi.geometry();
var CRS = 'EPSG:32638';
var SCALE = 300;
var MAX_CLOUD = 1;

var SENSORS = {
  L5: 'LANDSAT/LT05/C02/T1_L2',
  L7: 'LANDSAT/LE07/C02/T1_L2',
  L8: 'LANDSAT/LC08/C02/T1_L2',
  L9: 'LANDSAT/LC09/C02/T1_L2'
};

var PIXEL_BITS = {fill: 0, dilated: 1, cirrus: 2, cloud: 3, shadow: 4};
var RADSAT_BITS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

function lowCloud(id, name) {
  return ee.ImageCollection(id)
    .filterBounds(geom)
    .filter(ee.Filter.calendarRange(6, 8, 'month'))
    .filter(ee.Filter.lte('CLOUD_COVER', MAX_CLOUD))
    .select(['QA_PIXEL', 'QA_RADSAT'])
    .map(function (img) { return img.set('sensor', name); });
}

var col = lowCloud(SENSORS.L5, 'L5')
  .merge(lowCloud(SENSORS.L7, 'L7'))
  .merge(lowCloud(SENSORS.L8, 'L8'))
  .merge(lowCloud(SENSORS.L9, 'L9'));

var rows = col.map(function (img) {
  var qa = img.select('QA_PIXEL');
  var rs = img.select('QA_RADSAT');
  var foot = qa.gte(0);   // 1 inside footprint, masked outside: means are shares of footprint
  var bands = ee.Image.cat(Object.keys(PIXEL_BITS).map(function (k) {
    return qa.bitwiseAnd(1 << PIXEL_BITS[k]).neq(0).rename('px_' + k);
  }));
  var radsat = ee.Image.cat(RADSAT_BITS.map(function (b) {
    return rs.bitwiseAnd(1 << b).neq(0).rename('rs_bit' + (b < 10 ? '0' : '') + b);
  }));
  var anySat = rs.neq(0).rename('rs_any');
  var stats = bands.addBands(radsat).addBands(anySat).updateMask(foot).reduceRegion({
    reducer: ee.Reducer.mean(), geometry: geom, scale: SCALE, crs: CRS, maxPixels: 1e10, tileScale: 4
  });
  return ee.Feature(null, stats).set({
    scene_id: img.get('LANDSAT_PRODUCT_ID'),
    sensor: img.get('sensor'),
    date: img.date().format('YYYY-MM-dd'),
    cloud_cover_scene: img.get('CLOUD_COVER')
  });
});

print('Near-cloud-free summer scenes:', col.size());
print('First 5 rows:', rows.limit(5));

Export.table.toDrive({
  collection: rows, description: '01b_qa_diagnostic', folder: 'Riyadh_SUHI',
  fileNamePrefix: '01b_qa_diagnostic', fileFormat: 'CSV'
});
