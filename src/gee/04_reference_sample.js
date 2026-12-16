/**
 * 04_reference_sample.js | Riyadh SUHI | Phase 2, step 5 (accuracy assessment, Olofsson et al. 2014)
 * Version 2 (2026-12-08)
 *
 * Draws the stratified random validation sample from ONE frozen LULC map (one epoch per run).
 * Strata = the map classes. Seed 42. Points within EXCLUDE_M of any training point are removed.
 * Points are shuffled before IDs are given, so an ID says nothing about the mapped class.
 *
 * CHANGES IN VERSION 2
 *   - Samples and counts on the frozen map's OWN grid (lulc.projection()), so every point is the
 *     centre of a real map pixel. This changes which points are drawn: a v1 sample does not match.
 *   - Map cast to integer (safe histogram keys and class filters).
 *   - Unweighted histogram: whole-number pixel counts in the strata table.
 *   - Prints the projection check, the share of each stratum lost to the exclusion buffer,
 *     and drawn vs target per class.
 *   - New export: 30 m pixel footprints as KML, for labelling "most of the pixel".
 *   - Blind CSV has img_source and img_date columns for the imagery used per point.
 *
 * BEFORE RUNNING (once per epoch)
 *   1. Freeze the map: no more training changes after this sample is drawn.
 *   2. Upload the frozen map as an image asset:
 *        Assets > NEW > Image upload (GeoTIFF) > data/interim/LULC/02_lulc_E4_2025.tif
 *        Asset ID: lulc_E4_2025   (lulc_E1_1989, lulc_E2_2001, lulc_E3_2013 for the others)
 *   3. Check that the training-point backup asset exists (made by the epoch script):
 *        projects/ee-shahidusmaninfo/assets/training_points_E4_2025
 *      If it does not, set USE_TRAINING_ASSET = false (no exclusion buffer; note it in the worklog).
 *
 * RUN, THEN CHECK THE CONSOLE BEFORE EXPORTING
 *   a. Projection: EPSG:32638 and nominal scale 30. If not, re-export the map on that grid.
 *   b. Predicted SE of overall accuracy <= 0.015.
 *   c. Share of each stratum inside the exclusion zone. If Water or Vegetation is above about 0.10,
 *      set EXCLUDE_M = 30 and run again. Write the shares in the worklog (methods sentence).
 *   d. Drawn vs target: every class must reach its target.
 *   Then run the 5 export tasks ONCE. After that the sample is frozen: do not edit this script.
 *
 * OUTPUTS (Drive folder Riyadh_SUHI)  ->  save in data/raw/reference/
 *   04_ref_<TAG>_blind.csv    point_id, lon, lat, x_utm, y_utm, ref_class (0 = to label),
 *                             confidence (0), img_source, img_date, note
 *   04_ref_<TAG>_blind.kml    point_id only, for Google Earth Pro
 *   04_ref_<TAG>_pixels.kml   30 m pixel squares with point_id, for Google Earth Pro
 *   04_ref_<TAG>_key.csv      point_id, map_class   (DO NOT OPEN while labelling: keep in key/)
 *   04_strata_<TAG>.csv       class, mapped pixels, area, weight Wi, sample size ni
 *
 * LABELLING RULES (write the code in ref_class of the blind CSV)
 *   1 Built-up    roofs, roads, paved surfaces, construction sites with structures
 *   2 Vegetation  irrigated fields, parks, palm groves, green wadi floors
 *   3 Barren land sand, rock, bare soil, cleared plots, unpaved desert
 *   4 Water       open water (lakes, ponds, treatment lagoons)
 *   Label what covers most of the 30 m pixel square IN THE EPOCH YEAR. confidence: 3 sure,
 *   2 likely, 1 unsure. Never change a label after seeing the map class.
 *   Imagery per epoch (write the source and the CAPTURE date in img_source / img_date):
 *     2025  Esri Wayback with the metadata layer on, or Google Earth Pro; Sentinel-2 as a check
 *     2013  Google Earth Pro historical; early Wayback releases; Landsat 8
 *     2001  Google Earth Pro historical if covered; SPOT 4 (Spot World Heritage)
 *     1989  SPOT 1 10 m pan (Spot World Heritage); Landsat 5 scene NOT used in the classification
 */

// ===================== SETTINGS =====================
var EPOCH = 2025;                        // 1989, 2001, 2013 or 2025
var SEED = 42;
var EXCLUDE_M = 30;                      // minimum distance from any training point. Was 90: E4 run on
                                         // 2026-12-08 lost 15.9% of Water to the 90 m zone, so reduced to 30
var OVERSAMPLE = 1.6;                    // draw extra, then thin to the target after the exclusion
var USE_TRAINING_ASSET = true;
var DRIVE_FOLDER = 'Riyadh_SUHI';
var CRS = 'EPSG:32638';                  // D-01 (used for UTM coordinates and footprints)
var SCALE = 30;                          // expected pixel size of the frozen map, in metres

// Sample size per stratum (class code: n). SE 0.015 design: 458 points (100, 75, 208, 75).
var ALLOC = {1: 100, 2: 75, 3: 208, 4: 75};
// Expected user's accuracy per class, used only to predict the standard error of overall accuracy.
var U_EXPECTED = {1: 0.85, 2: 0.80, 3: 0.95, 4: 0.90};

var EPOCHS = {
  1989: {id: 'E1', title: 'Late-1980s baseline'},
  2001: {id: 'E2', title: 'Turn-of-century expansion'},
  2013: {id: 'E3', title: 'Pre-Metro, pre-Vision 2030 city'},
  2025: {id: 'E4', title: 'Vision 2030 / Green Riyadh era'}
};
var CLASS_NAMES = {1: 'Built-up', 2: 'Vegetation', 3: 'Barren land', 4: 'Water'};

// ===================== INPUTS =====================
var E = EPOCHS[EPOCH];
var TAG = E.id + '_' + EPOCH;
var ASSET_ROOT = 'projects/ee-shahidusmaninfo/assets/';
var aoi = ee.FeatureCollection(ASSET_ROOT + 'Riyadh_city');
var geom = aoi.geometry();
var lulc = ee.Image(ASSET_ROOT + 'lulc_' + TAG).select(0).toInt().rename('map_class').clip(geom);
var proj = lulc.projection();            // the frozen map's own grid: all counting and sampling use it
var classes = [1, 2, 3, 4];

print('Epoch', EPOCH + ' (' + E.id + '): ' + E.title);
print('CHECK a. Map projection (must be ' + CRS + ')', proj.crs());
print('CHECK a. Map pixel size in m (must be ' + SCALE + ')', proj.nominalScale());

// ===================== STRATA (mapped pixel counts) =====================
// No scale/crs given: reduceRegion works on the map's own grid.
var hist = ee.Dictionary(lulc.reduceRegion({
  reducer: ee.Reducer.frequencyHistogram().unweighted(), geometry: geom,
  maxPixels: 1e13, tileScale: 4
}).get('map_class'));

var total = ee.Number(classes.reduce(function (acc, c) {
  return ee.Number(acc).add(ee.Number(hist.get(String(c), 0)));
}, 0));

var strata = ee.FeatureCollection(classes.map(function (c) {
  var px = ee.Number(hist.get(String(c), 0));
  return ee.Feature(null, {
    epoch: EPOCH, epoch_id: E.id, title: E.title, class: c, class_name: CLASS_NAMES[c],
    mapped_px: px, area_km2: px.multiply(SCALE * SCALE).divide(1e6),
    weight_Wi: px.divide(total), n_sample: ALLOC[c], u_expected: U_EXPECTED[c]
  });
}));

// Predicted SE of overall accuracy: sqrt( sum Wi^2 * Ui(1-Ui) / (ni - 1) )   (Olofsson et al. 2014, eq. 5)
var varOA = ee.Number(classes.reduce(function (acc, c) {
  var w = ee.Number(hist.get(String(c), 0)).divide(total);
  var u = U_EXPECTED[c];
  return ee.Number(acc).add(w.pow(2).multiply(u * (1 - u)).divide(ALLOC[c] - 1));
}, 0));

print('Strata (mapped pixels, weights, sample sizes)', strata);
print('Total sample size', classes.reduce(function (a, c) { return a + ALLOC[c]; }, 0));
print('CHECK b. Predicted SE of overall accuracy (target <= 0.015)', varOA.sqrt());

// ===================== DRAW =====================
// projection = the map's own grid and no scale: each point is the centre of a real map pixel.
var draw = lulc.stratifiedSample({
  numPoints: 0,
  classBand: 'map_class',
  region: geom,
  projection: proj,
  seed: SEED,
  classValues: classes,
  classPoints: classes.map(function (c) { return Math.ceil(ALLOC[c] * OVERSAMPLE); }),
  geometries: true,
  dropNulls: true,
  tileScale: 4
});

if (USE_TRAINING_ASSET) {
  var training = ee.FeatureCollection(ASSET_ROOT + 'training_points_' + TAG);
  draw = ee.Join.inverted().apply(draw, training, ee.Filter.withinDistance({
    distance: EXCLUDE_M, leftField: '.geo', rightField: '.geo', maxError: 1
  }));
  print('Training points used for exclusion', training.size());

  // Share of each stratum that can never be sampled (inside EXCLUDE_M of a training point)
  var zone = training.map(function (f) { return f.buffer(EXCLUDE_M, 1); }).union(1).geometry();
  var lost = ee.Dictionary(lulc.reduceRegion({
    reducer: ee.Reducer.frequencyHistogram().unweighted(), geometry: zone,
    maxPixels: 1e13, tileScale: 4
  }).get('map_class'));
  print('CHECK c. Share of each stratum inside the exclusion zone (want < 0.10)',
    ee.Dictionary.fromLists(
      classes.map(function (c) { return CLASS_NAMES[c]; }),
      classes.map(function (c) {
        return ee.Number(lost.get(String(c), 0)).divide(ee.Number(hist.get(String(c), 0)).max(1));
      })));
}

// Thin each stratum to its target size
var picked = ee.FeatureCollection(classes.map(function (c) {
  return draw.filter(ee.Filter.eq('map_class', c))
    .randomColumn('r_pick', SEED).sort('r_pick').limit(ALLOC[c]);
})).flatten();

// Shuffle, then give IDs so the ID carries no class information
var shuffled = picked.randomColumn('r_id', SEED + 1).sort('r_id');
var list = shuffled.toList(shuffled.size());
var points = ee.FeatureCollection(ee.List.sequence(0, list.size().subtract(1)).map(function (i) {
  var f = ee.Feature(list.get(i));
  var ll = f.geometry().transform('EPSG:4326', 1).coordinates();
  var xy = f.geometry().transform(CRS, 1).coordinates();
  var pid = ee.String(TAG + '_').cat(ee.Number(i).add(1).int().format('%03d'));
  return ee.Feature(f.geometry(), {
    point_id: pid, map_class: f.get('map_class'),
    lon: ll.get(0), lat: ll.get(1), x_utm: xy.get(0), y_utm: xy.get(1)
  });
}));

// One request for all four classes (four separate prints re-run the whole draw four times)
var counts = ee.Dictionary(points.aggregate_histogram('map_class'));
print('CHECK d. Points drawn per class (must equal the target in brackets)', ee.Dictionary.fromLists(
  classes.map(function (c) { return CLASS_NAMES[c] + ' (target ' + ALLOC[c] + ')'; }),
  classes.map(function (c) { return counts.get(String(c), 0); })));

// 30 m pixel squares around each point, for judging what covers most of the pixel
var HALF = SCALE / 2;
var footprints = points.map(function (f) {
  var x = ee.Number(f.get('x_utm')), y = ee.Number(f.get('y_utm'));
  var sq = ee.Geometry.Rectangle(
    [x.subtract(HALF), y.subtract(HALF), x.add(HALF), y.add(HALF)], CRS, false);
  return ee.Feature(sq, {point_id: f.get('point_id')});
});

// ===================== EXPORTS (run once, after all four checks pass) =====================
var blind = points.map(function (f) {
  return f.select(['point_id', 'lon', 'lat', 'x_utm', 'y_utm'])
    .set({ref_class: 0, confidence: 0, img_source: '-', img_date: '-', note: '-'});
});
Export.table.toDrive({
  collection: blind, description: '04_ref_' + TAG + '_blind', folder: DRIVE_FOLDER,
  fileNamePrefix: '04_ref_' + TAG + '_blind', fileFormat: 'CSV',
  selectors: ['point_id', 'lon', 'lat', 'x_utm', 'y_utm', 'ref_class', 'confidence',
              'img_source', 'img_date', 'note']
});
Export.table.toDrive({
  collection: points.select(['point_id']), description: '04_ref_' + TAG + '_blind_kml',
  folder: DRIVE_FOLDER, fileNamePrefix: '04_ref_' + TAG + '_blind', fileFormat: 'KML'
});
Export.table.toDrive({
  collection: footprints, description: '04_ref_' + TAG + '_pixels_kml',
  folder: DRIVE_FOLDER, fileNamePrefix: '04_ref_' + TAG + '_pixels', fileFormat: 'KML'
});
Export.table.toDrive({
  collection: points, description: '04_ref_' + TAG + '_key', folder: DRIVE_FOLDER,
  fileNamePrefix: '04_ref_' + TAG + '_key', fileFormat: 'CSV',
  selectors: ['point_id', 'map_class', 'lon', 'lat', 'x_utm', 'y_utm']
});
Export.table.toDrive({
  collection: strata, description: '04_strata_' + TAG, folder: DRIVE_FOLDER,
  fileNamePrefix: '04_strata_' + TAG, fileFormat: 'CSV',
  selectors: ['epoch', 'epoch_id', 'title', 'class', 'class_name', 'mapped_px', 'area_km2',
              'weight_Wi', 'n_sample', 'u_expected']
});

// ===================== MAP =====================
// The LULC layer is off by default: keep it off while labelling, so the map does not bias you.
Map.centerObject(aoi, 10);
Map.addLayer(lulc, {min: 1, max: 4, palette: ['d7191c', '1a9641', 'e6c88c', '2b83ba']},
             'Frozen LULC ' + TAG + ' (keep OFF while labelling)', false);
Map.addLayer(footprints.style({color: 'ffff00', fillColor: '00000000', width: 1}), {},
             'Pixel footprints (30 m)', false);
Map.addLayer(points.style({color: 'ff00ff', pointSize: 4}), {}, 'Validation points (blind)');
Map.addLayer(aoi.style({color: 'black', fillColor: '00000000', width: 2}), {}, 'AOI outline');
