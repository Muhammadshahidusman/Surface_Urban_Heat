/**
 * 06_lst_modis.js | Riyadh SUHI | Phase 3, task 3.5
 *
 * MODIS Aqua MYD11A2 (collection 061) summer day and night LST, 2003 to 2025.
 * Summer = 8-day composites that start from 1 June to 31 August. Good-quality pixels only
 * (D-23: QC bits 0-1 = 00 or 01, and LST error flag bits 6-7 <= 2 K). Median per summer, plus the count of valid composites.
 * Aqua overpasses near 13:30 (day) and 01:30 (night) local solar time.
 *
 * Outputs (Drive folder Riyadh_SUHI)
 *   modis_day_YYYY.tif     bands: day_C, n_day       (1 km, EPSG:32638)
 *   modis_night_YYYY.tif   bands: night_C, n_night   (1 km, EPSG:32638)
 *   06_modis_summer_means.csv   AOI mean and standard deviation of day and night LST per summer
 *
 * HOW TO RUN: click Run, then run the export tasks in the Tasks tab. 46 images (23 day, 23 night) and 1 table.
 * day_minus_night_C in the table is the AOI day mean minus night mean; it is NOT SUHI intensity (Phase 4).
 */

// ===================== USER SETTINGS =====================
var START_YEAR = 2013;   // test year after D-23; then set 2003
var END_YEAR = 2013;     // then set 2025
var DRIVE_FOLDER = 'Riyadh_SUHI';
var SCALE = 1000;
var CRS = 'EPSG:32638';     // D-01
var EXPORT_IMAGES = true;
var EXPORT_TABLE = true;

// ===================== STUDY AREA =====================
var aoi = ee.FeatureCollection('projects/ee-shahidusmaninfo/assets/Riyadh_city');
var aoiGeom = aoi.geometry();
Map.centerObject(aoi, 9);
Map.addLayer(aoi.style({color: 'black', fillColor: '00000000', width: 2}), {}, 'AOI outline');

var myd = ee.ImageCollection('MODIS/061/MYD11A2');

// Quality filter (D-23): keep mandatory QA 00 (good) or 01 (other quality) AND LST error flag <= 2 K
// (QC bits 6-7 = 00 or 01). Good-only (00) removed most of the urban core, because MODIS rates urban
// emissivity as uncertain; that would bias any SUHI estimate (2013 test, 2026-12-08).
function qcOk(qc) {
  var mandatory = qc.bitwiseAnd(3);                 // bits 0-1
  var lstErr = qc.rightShift(6).bitwiseAnd(3);      // bits 6-7: 0 = <=1 K, 1 = <=2 K, 2 = <=3 K, 3 = >3 K
  return mandatory.lte(1).and(lstErr.lte(1));
}
function goodOnly(img) {
  var day = img.select('LST_Day_1km').updateMask(qcOk(img.select('QC_Day')))
    .multiply(0.02).subtract(273.15).rename('day_C');
  var night = img.select('LST_Night_1km').updateMask(qcOk(img.select('QC_Night')))
    .multiply(0.02).subtract(273.15).rename('night_C');
  return day.addBands(night);
}

function summerImage(yr) {
  var col = myd.filterDate(ee.Date.fromYMD(yr, 6, 1), ee.Date.fromYMD(yr, 9, 1)).map(goodOnly);
  return col.median()
    .addBands(col.select('day_C').count().rename('n_day'))
    .addBands(col.select('night_C').count().rename('n_night'))
    .toFloat().clip(aoiGeom)
    .set({year: yr});
}

var years = [];
for (var y = START_YEAR; y <= END_YEAR; y++) { years.push(y); }

var means = [];
years.forEach(function (yr) {
  var img = summerImage(yr);
  if (EXPORT_IMAGES) {
    [['day', ['day_C', 'n_day']], ['night', ['night_C', 'n_night']]].forEach(function (p) {
      var name = 'modis_' + p[0] + '_' + yr;
      Export.image.toDrive({
        image: img.select(p[1]),
        description: name,
        folder: DRIVE_FOLDER,
        fileNamePrefix: name,
        region: aoiGeom,
        scale: SCALE,
        crs: CRS,
        maxPixels: 1e9,
        fileFormat: 'GeoTIFF'
      });
    });
  }
  var r = img.select(['day_C', 'night_C']).reduceRegion({
    reducer: ee.Reducer.mean().combine(ee.Reducer.stdDev(), null, true),
    geometry: aoiGeom, scale: SCALE, maxPixels: 1e9
  });
  means.push(ee.Feature(null, {
    year: yr,
    day_mean_C: r.get('day_C_mean'),
    day_sd_C: r.get('day_C_stdDev'),
    night_mean_C: r.get('night_C_mean'),
    night_sd_C: r.get('night_C_stdDev'),
    day_minus_night_C: ee.Number(r.get('day_C_mean')).subtract(ee.Number(r.get('night_C_mean')))
  }));
});

var meansFc = ee.FeatureCollection(means);
print('MODIS summer AOI means', meansFc);

if (EXPORT_TABLE) {
  Export.table.toDrive({
    collection: meansFc,
    description: '06_modis_summer_means',
    folder: DRIVE_FOLDER,
    fileNamePrefix: '06_modis_summer_means',
    fileFormat: 'CSV'
  });
}

// ===================== MAP =====================
var last = summerImage(END_YEAR);
var pal = ['2c7bb6', 'abd9e9', 'ffffbf', 'fdae61', 'd7191c'];
Map.addLayer(last.select('day_C'), {min: 30, max: 50, palette: pal}, 'MODIS day, ' + END_YEAR);
Map.addLayer(last.select('night_C'), {min: 15, max: 35, palette: pal}, 'MODIS night, ' + END_YEAR);
Map.addLayer(last.select('n_day'), {min: 0, max: 12, palette: ['ffffff', '000000']}, 'Valid day composites (white 0, black 12)', false);
Map.addLayer(last.select('n_night'), {min: 0, max: 12, palette: ['ffffff', '000000']}, 'Valid night composites (white 0, black 12)', false);
