/**
 * 05_lst_landsat.js | Riyadh SUHI | Phase 3, tasks 3.1 to 3.4
 *
 * Annual summer (June to August) land surface temperature from Landsat, 1989 to 2025 (37 summers; D-21).
 * Method: single-channel algorithm of Jimenez-Munoz and Sobrino (JM&S).
 *   Ts = gamma * [ (1/eps) * (psi1 * Lsen + psi2) + psi3 ] + delta
 *   gamma = Tsen^2 / (bgamma * Lsen);  delta = Tsen - Tsen^2 / bgamma
 *   psi1 = 1/tau, psi2 = -Ld - Lu/tau, psi3 = Ld  (exact atmospheric functions, D-22), taken per pixel from the
 *   Landsat C2 Level-2 atmospheric layers ST_ATRAN (tau), ST_URAD (Lu) and ST_DRAD (Ld).
 *
 * Inputs
 *   - Landsat Collection 2 Level-2 (QA mask, SR for NDVI, ST product for comparison)
 *   - Landsat Collection 2 Tier 1 TOA (brightness temperature, joined by system:index)
 *   - ASTER GED v3 bare-soil emissivity (D-06); NDVI-threshold emissivity as sensitivity run
 *   - C2 L2 atmospheric layers ST_ATRAN, ST_URAD, ST_DRAD (D-22; replaces the water-vapour polynomials of D-20)
 * Sensor rule (D-17, D-21): L5 1989-2002, L7 2003-2012 (SLC-off, median fills gaps), L8 2013-2025, L9 2022-2025.
 * QA mask (D-18): QA_PIXEL bits 0-4 only.
 *
 * Outputs (Drive folder Riyadh_SUHI)
 *   lst_summer_YYYY.tif   bands: LST_ged, LST_ndvi, ST_c2 (all degrees C), n_valid
 *   05_lst_scene_stats_START_END.csv   per-scene bias and RMSE against the C2 ST product (gate: RMSE < 2 K)
 *
 * HOW TO RUN
 *   1. Set START_YEAR and END_YEAR below. Run in batches of about 6 years.
 *   2. Click Run. Open the Tasks tab and run every export task.
 *   3. Set SENSOR_OVERRIDE to 'L5' then 'L7' for 1999-2002 (and 'L7' then 'L8' for 2013) to export
 *      the overlap-year comparison needed for task 3.4. Set it back to null afterwards.
 *
 * Fixed 2026-12-07: all inputs on the Landsat thermal grid (first version masked every pixel).
 * 2026-12-07 (D-22): TM water-vapour polynomials gave +3.6 to +4.4 K bias for L5/L7 (r = 0.87-0.89 with w);
 * all sensors now use the per-pixel C2 atmospheric layers, so 1989-2025 share one method.
 * C2 ST then shares the atmospheric correction, so the C2 comparison mainly tests emissivity;
 * the independent check is MODIS (06_lst_modis.js).
 */

// ===================== USER SETTINGS =====================
// Batch runs (change both numbers each time): 1989-1995, 1996-2002, 2003-2008, 2009-2012, 2013-2019, 2020-2025
var START_YEAR = 1989;
var END_YEAR = 1995;
var YEARS_OVERRIDE = null;          // e.g. [1998, 2013] for a quick test; null = use START_YEAR..END_YEAR
var SENSOR_OVERRIDE = null;      // null = sensor by period (D-17); or 'L5', 'L7', 'L8', 'L9' (task 3.4 only)
var EXPORT_IMAGES = true;
var EXPORT_SCENE_TABLE = true;
var DRIVE_FOLDER = 'Riyadh_SUHI';
var MAX_SCENE_CLOUD = 30;        // percent, before pixel masking (config landsat.max_scene_cloud)
var SCALE = 30;
var TABLE_SCALE = 300;           // scene comparison table only; 300 m keeps it fast
var CRS = 'EPSG:32638';          // D-01

// ===================== STUDY AREA =====================
var AOI_ASSET = 'projects/ee-shahidusmaninfo/assets/Riyadh_city';   // must match the LULC scripts
var aoi = ee.FeatureCollection(AOI_ASSET);
var aoiGeom = aoi.geometry();
Map.centerObject(aoi, 9);
Map.addLayer(aoi.style({color: 'black', fillColor: '00000000', width: 2}), {}, 'AOI outline');

// ===================== SENSOR TABLE =====================
// k1, k2: thermal conversion constants from the Landsat metadata (W m-2 sr-1 um-1, K).
// bgamma = c2 / lambda (K): JM&S approximation of the Planck linearisation, per sensor.
// gedWeights: weights that turn ASTER GED bands 13 and 14 into the Landsat thermal band.
//   Simple 50:50 mean for now. Replace with the Malakar et al. (2018) regression.   VERIFY
var SENSORS = {
  L5: {
    l2: 'LANDSAT/LT05/C02/T1_L2', toa: 'LANDSAT/LT05/C02/T1_TOA',
    thermalToa: 'B6', stBand: 'ST_B6', green: 'SR_B2', red: 'SR_B3', nir: 'SR_B4', swir1: 'SR_B5',
    k1: 607.76, k2: 1260.56, bgamma: 1256,
    gedWeights: {emissivity_band13: 0.5, emissivity_band14: 0.5},
    years: [1989, 2002]
  },
  L7: {
    l2: 'LANDSAT/LE07/C02/T1_L2', toa: 'LANDSAT/LE07/C02/T1_TOA',
    thermalToa: 'B6_VCID_1', stBand: 'ST_B6', green: 'SR_B2', red: 'SR_B3', nir: 'SR_B4', swir1: 'SR_B5',
    k1: 666.09, k2: 1282.71, bgamma: 1277,
    gedWeights: {emissivity_band13: 0.5, emissivity_band14: 0.5},
    years: [2003, 2012]
  },
  L8: {
    l2: 'LANDSAT/LC08/C02/T1_L2', toa: 'LANDSAT/LC08/C02/T1_TOA',
    thermalToa: 'B10', stBand: 'ST_B10', green: 'SR_B3', red: 'SR_B4', nir: 'SR_B5', swir1: 'SR_B6',
    k1: 774.8853, k2: 1321.0789, bgamma: 1324,
    gedWeights: {emissivity_band13: 0.5, emissivity_band14: 0.5},
    years: [2013, 2025]
  },
  L9: {
    l2: 'LANDSAT/LC09/C02/T1_L2', toa: 'LANDSAT/LC09/C02/T1_TOA',
    thermalToa: 'B10', stBand: 'ST_B10', green: 'SR_B3', red: 'SR_B4', nir: 'SR_B5', swir1: 'SR_B6',
    k1: 799.0284, k2: 1329.2405, bgamma: 1324,
    gedWeights: {emissivity_band13: 0.5, emissivity_band14: 0.5},
    years: [2022, 2025]
  }
};

// ===================== EMISSIVITY SETTINGS (config lst.emissivity) =====================
var NDVI_SOIL = 0.2;
var NDVI_VEG = 0.5;
var E_SOIL_NDVI = 0.966;   // NDVI-threshold sensitivity run only
var E_VEG = 0.973;
var E_WATER = 0.991;
var E_SOIL_FALLBACK = 0.966; // used where ASTER GED has no value

var ged = ee.Image('NASA/ASTER_GED/AG100_003');   // emissivity_band10..14, scale 0.001
// Atmospheric correction comes from the C2 L2 layers (D-22); no reanalysis input is needed.

// ===================== HELPERS =====================
function sensorsForYear(y) {
  if (SENSOR_OVERRIDE) { return [SENSOR_OVERRIDE]; }
  var out = [];
  ['L5', 'L7', 'L8', 'L9'].forEach(function (k) {
    var r = SENSORS[k].years;
    if (y >= r[0] && y <= r[1]) { out.push(k); }
  });
  return out;
}

// QA_PIXEL bits 0-4: fill, dilated cloud, cirrus, cloud, shadow (D-18)
function maskQA(img) {
  var bad = img.select('QA_PIXEL').bitwiseAnd(31).neq(0);
  return img.updateMask(bad.not());
}

function scaleSR(img, band) {
  return img.select(band).multiply(0.0000275).add(-0.2);
}

function sceneLST(img, k) {
  var S = SENSORS[k];
  var toa = ee.Image(img.get('toa'));

  // Everything is anchored to the Landsat 30 m thermal grid. Mixing images from different grids
  // (constant images, ASTER GED at 100 m) masked every pixel in the first version (05b debug, 2026-12-07).
  var T = toa.select(S.thermalToa).rename('T');
  var zero = T.multiply(0);

  // Vegetation cover and water from Level-2 surface reflectance (same grid)
  var red = scaleSR(img, S.red);
  var nir = scaleSR(img, S.nir);
  var green = scaleSR(img, S.green);
  var swir1 = scaleSR(img, S.swir1);
  var ndvi = nir.subtract(red).divide(nir.add(red));
  var mndwi = green.subtract(swir1).divide(green.add(swir1));
  var water = ndvi.lt(0).and(mndwi.gt(0));
  var fvc = ndvi.subtract(NDVI_SOIL).divide(NDVI_VEG - NDVI_SOIL).clamp(0, 1).pow(2);
  var oneMinusFvc = fvc.multiply(-1).add(1);

  // (a) D-06: ASTER GED bare-soil endmember, resampled onto the Landsat grid, mixed with vegetation by FVC
  var epsSoil = ged.select('emissivity_band13').multiply(S.gedWeights.emissivity_band13)
    .add(ged.select('emissivity_band14').multiply(S.gedWeights.emissivity_band14))
    .multiply(0.001).unmask(E_SOIL_FALLBACK).resample('bilinear');
  epsSoil = zero.add(epsSoil);   // anchors to the Landsat grid without a forced reproject (much faster)
  var epsGed = epsSoil.multiply(oneMinusFvc).add(fvc.multiply(E_VEG)).where(water, E_WATER);

  // (b) Sensitivity run: NDVI threshold with a single soil value (Sobrino et al. 2004)
  var epsNdvi = zero.add(E_SOIL_NDVI).multiply(oneMinusFvc).add(fvc.multiply(E_VEG)).where(water, E_WATER);

  // Exact atmospheric functions from the C2 L2 atmospheric layers (D-22), same 30 m grid
  var tau = img.select('ST_ATRAN').multiply(0.0001);
  var Lu = img.select('ST_URAD').multiply(0.001);
  var Ld = img.select('ST_DRAD').multiply(0.001);
  var p1 = zero.add(ee.Image(1).divide(tau));
  var p2 = zero.add(Ld.multiply(-1).subtract(Lu.divide(tau)));
  var p3 = zero.add(Ld);

  var stack = T
    .addBands(epsGed.rename('eg'))
    .addBands(epsNdvi.rename('en'))
    .addBands(p1.rename('p1'))
    .addBands(p2.rename('p2'))
    .addBands(p3.rename('p3'));

  // Jimenez-Munoz and Sobrino single-channel: L = k1/(exp(k2/T)-1); gamma = T^2/(bg*L); delta = T - T^2/bg
  function jms(epsBand) {
    return stack.expression(
      '(T*T / (bg * (k1 / (exp(k2 / T) - 1)))) * ((p1 * (k1 / (exp(k2 / T) - 1)) + p2) / e + p3)' +
      ' + (T - T*T / bg) - 273.15',
      {T: stack.select('T'), e: stack.select(epsBand), p1: stack.select('p1'), p2: stack.select('p2'),
       p3: stack.select('p3'), k1: S.k1, k2: S.k2, bg: S.bgamma});
  }
  var lstGed = jms('eg').rename('LST_ged');
  var lstNdvi = jms('en').rename('LST_ndvi');

  // Landsat Collection 2 ST product, same scene, for validation (task 3.3)
  var stC2 = img.select(S.stBand).multiply(0.00341802).add(149.0).subtract(273.15).rename('ST_c2');

  var out = lstGed.addBands(lstNdvi).addBands(stC2);
  var ok = lstGed.gt(0).and(lstGed.lt(85)).and(stC2.gt(0)).and(stC2.lt(85))
    .and(img.select('QA_PIXEL').bitwiseAnd(31).eq(0));
  out = out.updateMask(ok);

  return out.set({
    'system:time_start': img.get('system:time_start'),
    'scene': img.get('system:index'),
    'sensor': k,
    'cloud': img.get('CLOUD_COVER'),
    'path': img.get('WRS_PATH'),
    'row': img.get('WRS_ROW')
  });
}

function sceneCollection(k, y) {
  var S = SENSORS[k];
  var start = ee.Date.fromYMD(y, 6, 1);
  var end = ee.Date.fromYMD(y, 9, 1);
  var l2 = ee.ImageCollection(S.l2).filterBounds(aoiGeom).filterDate(start, end)
    .filter(ee.Filter.lt('CLOUD_COVER', MAX_SCENE_CLOUD));
  var toa = ee.ImageCollection(S.toa).filterBounds(aoiGeom).filterDate(start, end);
  var joined = ee.ImageCollection(ee.Join.saveFirst('toa').apply(
    l2, toa, ee.Filter.equals({leftField: 'system:index', rightField: 'system:index'})));
  return joined.map(function (img) { return sceneLST(img, k); });
}

function yearCollection(y) {
  var ks = sensorsForYear(y);
  if (ks.length === 0) { return null; }
  var col = sceneCollection(ks[0], y);
  for (var i = 1; i < ks.length; i++) { col = col.merge(sceneCollection(ks[i], y)); }
  return col;
}

function sceneFeature(img) {
  var d = img.select('LST_ged').subtract(img.select('ST_c2')).rename('diff');
  var stack = d.addBands(d.pow(2).rename('diff2'))
    .addBands(img.select(['LST_ged', 'LST_ndvi', 'ST_c2']));
  var r = ee.Dictionary(stack.reduceRegion({
    reducer: ee.Reducer.mean().combine(ee.Reducer.count(), null, true),
    geometry: aoiGeom, scale: TABLE_SCALE, maxPixels: 1e10, tileScale: 16, bestEffort: true
  }));
  var msd = r.get('diff2_mean');
  return ee.Feature(null, {
    scene: img.get('scene'),
    date: ee.Date(img.get('system:time_start')).format('YYYY-MM-dd'),
    year: ee.Date(img.get('system:time_start')).get('year'),
    sensor: img.get('sensor'),
    path: img.get('path'),
    row: img.get('row'),
    cloud: img.get('cloud'),
    n_px: r.get('diff_count'),
    lst_ged_mean: r.get('LST_ged_mean'),
    lst_ndvi_mean: r.get('LST_ndvi_mean'),
    st_c2_mean: r.get('ST_c2_mean'),
    bias_ged_minus_c2: r.get('diff_mean'),
    rmse_ged_vs_c2: ee.Algorithms.If(msd, ee.Number(msd).sqrt(), -9999)
  });
}

// ===================== RUN =====================
var years = [];
if (YEARS_OVERRIDE) { years = YEARS_OVERRIDE; }
else { for (var y = START_YEAR; y <= END_YEAR; y++) { years.push(y); } }
var RUN_TAG = YEARS_OVERRIDE ? ('test_' + YEARS_OVERRIDE.join('_')) : (START_YEAR + '_' + END_YEAR);

var sceneTables = [];
var lastImage = null;

years.forEach(function (yr) {
  var col = yearCollection(yr);
  if (col === null) {
    print('No sensor defined for ' + yr + (SENSOR_OVERRIDE ? ' with SENSOR_OVERRIDE ' + SENSOR_OVERRIDE : ''));
    return;
  }
  print('Year ' + yr + ': sensors ' + sensorsForYear(yr).join('+') + ', scenes', col.size());

  var composite = col.select(['LST_ged', 'LST_ndvi', 'ST_c2']).median()
    .addBands(col.select('LST_ged').count().rename('n_valid'))
    .toFloat().clip(aoiGeom);
  lastImage = composite;

  if (EXPORT_IMAGES) {
    var tag = SENSOR_OVERRIDE ? ('_' + SENSOR_OVERRIDE) : '';
    Export.image.toDrive({
      image: composite,
      description: 'lst_summer_' + yr + tag,
      folder: DRIVE_FOLDER,
      fileNamePrefix: 'lst_summer_' + yr + tag,
      region: aoiGeom,
      scale: SCALE,
      crs: CRS,
      maxPixels: 1e10,
      fileFormat: 'GeoTIFF'
    });
  }
  sceneTables.push(col.map(sceneFeature));
});

if (EXPORT_SCENE_TABLE && sceneTables.length > 0) {
  var allScenes = ee.FeatureCollection(sceneTables).flatten();
  Export.table.toDrive({
    collection: allScenes,
    description: '05_lst_scene_stats_' + RUN_TAG + (SENSOR_OVERRIDE ? '_' + SENSOR_OVERRIDE : ''),
    folder: DRIVE_FOLDER,
    fileNamePrefix: '05_lst_scene_stats_' + RUN_TAG + (SENSOR_OVERRIDE ? '_' + SENSOR_OVERRIDE : ''),
    fileFormat: 'CSV'
  });
}

// ===================== MAP =====================
if (lastImage !== null) {
  var pal = ['2c7bb6', 'abd9e9', 'ffffbf', 'fdae61', 'd7191c'];
  Map.addLayer(lastImage.select('LST_ged'), {min: 30, max: 55, palette: pal}, 'LST (ASTER GED), last year, deg C');
  Map.addLayer(lastImage.select('LST_ndvi'), {min: 30, max: 55, palette: pal}, 'LST (NDVI threshold), last year', false);
  Map.addLayer(lastImage.select('ST_c2'), {min: 30, max: 55, palette: pal}, 'Landsat C2 ST, last year', false);
  Map.addLayer(lastImage.select('n_valid'), {min: 0, max: 15, palette: ['ffffff', '000000']}, 'Valid observations', false);
}
