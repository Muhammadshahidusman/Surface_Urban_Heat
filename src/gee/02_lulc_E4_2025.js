/**
 * 02_lulc_E4_2025.js
 * Project : Riyadh Surface Urban Heat (E:\Projects\Surface_Urban_Heat)
 * Epoch   : E4 | 2025 | Vision 2030 / Green Riyadh era
 * Sensors : Landsat 8 OLI + Landsat 9 OLI-2 (Collection 2, Tier 1, Level 2)
 * Scenes  : 36 summer (June-August) scenes, listed below (docs/10-epoch-scenes.md)
 *
 * What it does
 *   1. Builds the June-August median surface reflectance composite from the listed scenes only.
 *   2. Adds NDVI, NDBI, MNDWI, BSI and UI, the clear-observation count and the saturation count.
 *   3. Reads your four drawn training layers (builtup, vegetation, barrenLand, water).
 *   4. Random Forest, 500 trees, seed 42; then a 3 x 3 majority filter (locked requirement 2).
 *   5. Shows the map with a legend and exports composite, LULC map, training samples and mapped area.
 *
 * Training layers (Geometry Imports panel, gear icon of each layer)
 *   Name         Import as              class value   Colour
 *   builtup      Geometry or FeatureCollection   1     #d7191c (red)
 *   vegetation   Geometry or FeatureCollection   2     #1a9641 (green)
 *   barrenLand   Geometry or FeatureCollection   3     #e6c88c (sand)
 *   water        Geometry or FeatureCollection   4     #2b83ba (blue)
 *   The script assigns the 'class' property from the layer name, so you do not need to type it.
 *   Points and small polygons both work. Names must match exactly (case sensitive).
 *
 * Accuracy printed here is a DIAGNOSTIC ONLY (70/30 split of your own points). The accuracy that goes in
 * the paper comes from the independent stratified random sample (04_reference_sample.js, Olofsson 2014).
 */

// ============================================================================
// 0. EPOCH SETTINGS
// ============================================================================
var EPOCH = 2025;
var EPOCH_ID = 'E4';
var TITLE = 'Vision 2030 / Green Riyadh era';
var SCENES = {
  L8: [   // 18 scenes
    'LC08_L2SP_165043_20250604_20250607_02_T1',
    'LC08_L2SP_166042_20250611_20250618_02_T1',
    'LC08_L2SP_166043_20250611_20250618_02_T1',
    'LC08_L2SP_165043_20250620_20250627_02_T1',
    'LC08_L2SP_166042_20250627_20250710_02_T1',
    'LC08_L2SP_166043_20250627_20250710_02_T1',
    'LC08_L2SP_165043_20250706_20250715_02_T1',
    'LC08_L2SP_166042_20250713_20250725_02_T1',
    'LC08_L2SP_166043_20250713_20250725_02_T1',
    'LC08_L2SP_165043_20250722_20250730_02_T1',
    'LC08_L2SP_166042_20250729_20250807_02_T1',
    'LC08_L2SP_166043_20250729_20250807_02_T1',
    'LC08_L2SP_165043_20250807_20250815_02_T1',
    'LC08_L2SP_166042_20250814_20250821_02_T1',
    'LC08_L2SP_166043_20250814_20250821_02_T1',
    'LC08_L2SP_165043_20250823_20250828_02_T1',
    'LC08_L2SP_166042_20250830_20250903_02_T1',
    'LC08_L2SP_166043_20250830_20250903_02_T1'
  ],
  L9: [   // 18 scenes
    'LC09_L2SP_166042_20250603_20250605_02_T1',
    'LC09_L2SP_166043_20250603_20250605_02_T1',
    'LC09_L2SP_165043_20250612_20250614_02_T1',
    'LC09_L2SP_166042_20250619_20250621_02_T1',
    'LC09_L2SP_166043_20250619_20250621_02_T1',
    'LC09_L2SP_165043_20250628_20250630_02_T1',
    'LC09_L2SP_166042_20250705_20250707_02_T1',
    'LC09_L2SP_166043_20250705_20250707_02_T1',
    'LC09_L2SP_165043_20250714_20250716_02_T1',
    'LC09_L2SP_166042_20250721_20250725_02_T1',
    'LC09_L2SP_166043_20250721_20250725_02_T1',
    'LC09_L2SP_165043_20250730_20250801_02_T1',
    'LC09_L2SP_166042_20250806_20250808_02_T1',
    'LC09_L2SP_166043_20250806_20250808_02_T1',
    'LC09_L2SP_165043_20250815_20250817_02_T1',
    'LC09_L2SP_166042_20250822_20250824_02_T1',
    'LC09_L2SP_166043_20250822_20250824_02_T1',
    'LC09_L2SP_165043_20250831_20250902_02_T1'
  ]
};

// ============================================================================
// 1. FIXED SETTINGS (mirror src/config.yaml)
// ============================================================================
var aoi = ee.FeatureCollection('projects/ee-shahidusmaninfo/assets/Riyadh_city');
var geom = aoi.geometry();
var CRS = 'EPSG:32638';
var SCALE = 30;
var SEED = 42;
var N_TREES = 500;
var DRIVE_FOLDER = 'Riyadh_SUHI';
var TAG = EPOCH_ID + '_' + EPOCH;
var PRINT_AREAS = false;   // true = print mapped area in the Console (slow); the CSV export always runs

var COLLECTIONS = {
  L5: 'LANDSAT/LT05/C02/T1_L2', L7: 'LANDSAT/LE07/C02/T1_L2',
  L8: 'LANDSAT/LC08/C02/T1_L2', L9: 'LANDSAT/LC09/C02/T1_L2'
};
var BANDS_IN = {
  L5: ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'],
  L7: ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'],
  L8: ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'],
  L9: ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7']
};
var BANDS_OUT = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'];
// QA_RADSAT bits of the six reflective bands (bit = band number - 1)
var RADSAT_MASK = {L5: 95, L7: 95, L8: 126, L9: 126};   // L5/L7 bands 1-5,7; L8/L9 bands 2-7

var FEATURES = BANDS_OUT.concat(['NDVI', 'NDBI', 'MNDWI', 'BSI', 'UI']);
var CLASS_VALUES = [1, 2, 3, 4];
var CLASS_NAMES = ['Built-up', 'Vegetation', 'Barren land', 'Water'];
var CLASS_COLORS = ['d7191c', '1a9641', 'e6c88c', '2b83ba'];

// ============================================================================
// 2. COMPOSITE (D-17 sensors, D-18 mask)
// ============================================================================
function prep(sensor) {
  return function (img) {
    var clear = img.select('QA_PIXEL').bitwiseAnd(31).eq(0);   // fill, dilated cloud, cirrus, cloud, shadow
    var sr = img.select(BANDS_IN[sensor], BANDS_OUT).multiply(0.0000275).add(-0.2);
    var sat = img.select('QA_RADSAT').bitwiseAnd(RADSAT_MASK[sensor]).neq(0).rename('sat');
    return sr.addBands(sat).updateMask(clear);   // saturation is recorded, not masked (D-18)
  };
}

var col = ee.ImageCollection([]);
Object.keys(SCENES).forEach(function (s) {
  col = col.merge(ee.ImageCollection(COLLECTIONS[s])
    .filter(ee.Filter.inList('LANDSAT_PRODUCT_ID', SCENES[s]))
    .map(prep(s)));
});
var nListed = Object.keys(SCENES).reduce(function (a, s) { return a + SCENES[s].length; }, 0);
print(TAG + ' | ' + TITLE);
print('Scenes listed:', nListed, 'Scenes found in GEE:', col.size());

var sr = col.select(BANDS_OUT).median();
var composite = ee.Image.cat([
  sr,
  sr.normalizedDifference(['nir', 'red']).rename('NDVI'),
  sr.normalizedDifference(['swir1', 'nir']).rename('NDBI'),
  sr.normalizedDifference(['green', 'swir1']).rename('MNDWI'),
  sr.expression('((S + R) - (N + B)) / ((S + R) + (N + B))', {
    S: sr.select('swir1'), R: sr.select('red'), N: sr.select('nir'), B: sr.select('blue')
  }).rename('BSI'),
  sr.normalizedDifference(['swir2', 'nir']).rename('UI')
]).clip(geom).toFloat();
var nObs = col.select('blue').count().rename('n_obs').clip(geom);
var satCount = col.select('sat').sum().rename('sat_count').clip(geom);

// ============================================================================
// 3. MAP DISPLAY (layers listed bottom to top)
// ============================================================================
Map.centerObject(aoi, 10);
Map.setOptions('SATELLITE');
// The basemap is recent imagery: useful for 2025, but always confirm each point on the 2025 composite.

var VIS = {
  trueColour:  {bands: ['red', 'green', 'blue'], min: 0.03, max: 0.35, gamma: 1.2},
  falseColour: {bands: ['swir1', 'nir', 'red'], min: 0.03, max: 0.50, gamma: 1.1},
  urban:       {bands: ['swir2', 'swir1', 'red'], min: 0.03, max: 0.55, gamma: 1.1},
  ndvi:  {min: -0.1, max: 0.5, palette: ['8c510a', 'f6e8c3', 'c7e9c0', '1a9850', '00441b']},
  ndbi:  {min: -0.3, max: 0.3, palette: ['2166ac', 'f7f7f7', 'b2182b']},
  bsi:   {min: -0.2, max: 0.3, palette: ['1a9850', 'ffffbf', 'a6611a']},
  mndwi: {min: -0.5, max: 0.3, palette: ['f7f7f7', '9ecae1', '08306b']},
  nObs:  {min: 0, max: nListed, palette: ['440154', '3b528b', '21918c', '5ec962', 'fde725']},
  sat:   {min: 0, max: nListed, palette: ['ffffff', 'fc9272', 'cb181d']},
  lulc:  {min: 1, max: 4, palette: CLASS_COLORS}
};

Map.addLayer(composite, VIS.trueColour, TAG + ' True colour (R-G-B)', false);
Map.addLayer(composite, VIS.falseColour, TAG + ' False colour (SWIR1-NIR-R): use for labelling', true);
Map.addLayer(composite, VIS.urban, TAG + ' Urban false colour (SWIR2-SWIR1-R)', false);
Map.addLayer(composite.select('NDVI'), VIS.ndvi, TAG + ' NDVI', false);
Map.addLayer(composite.select('NDBI'), VIS.ndbi, TAG + ' NDBI', false);
Map.addLayer(composite.select('BSI'), VIS.bsi, TAG + ' BSI', false);
Map.addLayer(composite.select('MNDWI'), VIS.mndwi, TAG + ' MNDWI', false);
Map.addLayer(nObs, VIS.nObs, TAG + ' Clear observations', false);
Map.addLayer(satCount, VIS.sat, TAG + ' SWIR saturation count', false);

// ============================================================================
// 4. TRAINING DATA FROM THE DRAWN LAYERS
// ============================================================================
var CLASS_LAYERS = [
  {name: 'builtup',    value: 1, obj: (typeof builtup    !== 'undefined') ? builtup    : null},
  {name: 'vegetation', value: 2, obj: (typeof vegetation !== 'undefined') ? vegetation : null},
  {name: 'barrenLand', value: 3, obj: (typeof barrenLand !== 'undefined') ? barrenLand : null},
  {name: 'water',      value: 4, obj: (typeof water      !== 'undefined') ? water      : null}
];

function toTraining(obj, value) {
  var fc;
  if (obj instanceof ee.FeatureCollection) {
    fc = obj;
  } else {
    var g = ee.Geometry(obj);
    fc = ee.FeatureCollection(ee.Algorithms.If(
      g.type().equals('MultiPoint'),
      ee.FeatureCollection(g.coordinates().map(function (c) { return ee.Feature(ee.Geometry.Point(c)); })),
      ee.FeatureCollection([ee.Feature(g)])));
  }
  return fc.map(function (f) { return f.set('class', value); });
}

var missing = CLASS_LAYERS.filter(function (c) { return c.obj === null; }).map(function (c) { return c.name; });
var READY = missing.length === 0;

if (!READY) {
  print('Labelling mode. Draw these layers before classifying:', missing);
} else {
  var trainingPts = ee.FeatureCollection(CLASS_LAYERS.map(function (c) {
    return toTraining(c.obj, c.value);
  })).flatten();

  // Show the training points coloured by class
  CLASS_LAYERS.forEach(function (c, i) {
    Map.addLayer(trainingPts.filter(ee.Filter.eq('class', c.value))
      .style({color: CLASS_COLORS[i], pointSize: 4, width: 1, fillColor: CLASS_COLORS[i] + '88'}),
      {}, TAG + ' Training: ' + CLASS_NAMES[i], false);
  });

  var samples = composite.select(FEATURES).sampleRegions({
    collection: trainingPts, properties: ['class'], scale: SCALE,
    projection: ee.Projection(CRS).atScale(SCALE), tileScale: 4, geometries: true
  });
  print('Drawn features per class (1 Built-up, 2 Vegetation, 3 Barren, 4 Water):',
        trainingPts.aggregate_histogram('class'));
  print('Training pixels per class (target: 400, 250, 400, 150):', samples.aggregate_histogram('class'));

  // ==========================================================================
  // 5. RANDOM FOREST (500 trees) + 3 x 3 MAJORITY FILTER
  // ==========================================================================
  var rf = ee.Classifier.smileRandomForest({numberOfTrees: N_TREES, seed: SEED})
    .train({features: samples, classProperty: 'class', inputProperties: FEATURES});
  var classified = composite.select(FEATURES).classify(rf).rename('lulc');
  // On screen the 3 x 3 window follows the zoom level; in the export it is exactly 3 x 3 at 30 m.
  var lulc = classified.focalMode({radius: 1, kernelType: 'square', units: 'pixels'})
    .rename('lulc').clip(geom).toUint8();

  Map.addLayer(classified.clip(geom), VIS.lulc, TAG + ' LULC raw (before filter)', false);
  Map.addLayer(lulc, VIS.lulc, TAG + ' LULC (RF 500 + 3x3 majority)', true, 0.85);

  var imp = ee.Dictionary(rf.explain().get('importance'));
  print(ui.Chart.array.values(imp.values(), 0, imp.keys())
    .setChartType('ColumnChart')
    .setOptions({title: TAG + ' Random Forest variable importance', legend: {position: 'none'},
                 hAxis: {title: 'Feature'}, vAxis: {title: 'Importance'}}));

  // Diagnostic only: 70/30 split of the training pixels
  var split = samples.randomColumn('rand', SEED);
  var rfDiag = ee.Classifier.smileRandomForest({numberOfTrees: N_TREES, seed: SEED})
    .train({features: split.filter(ee.Filter.lt('rand', 0.7)), classProperty: 'class',
            inputProperties: FEATURES});
  var cm = split.filter(ee.Filter.gte('rand', 0.7)).classify(rfDiag)
    .errorMatrix('class', 'classification', CLASS_VALUES);
  print('DIAGNOSTIC ONLY (not for the paper): error matrix rows = reference 1-4, cols = map 1-4', cm);
  print('DIAGNOSTIC overall accuracy:', cm.accuracy());
  print('DIAGNOSTIC user accuracy (1-4):', cm.consumersAccuracy());
  print('DIAGNOSTIC producer accuracy (1-4):', cm.producersAccuracy());

  // ==========================================================================
  // 6. MAPPED AREA (pixel counting; error-adjusted areas come later, Olofsson 2014)
  // ==========================================================================
  var areas = ee.Image.pixelArea().divide(1e6).addBands(lulc).reduceRegion({
    reducer: ee.Reducer.sum().group({groupField: 1, groupName: 'class'}),
    geometry: geom, scale: SCALE, crs: CRS, maxPixels: 1e13, tileScale: 4
  });
  var areaFC = ee.FeatureCollection(ee.List(areas.get('groups')).map(function (d) {
    d = ee.Dictionary(d);
    var cls = ee.Number(d.get('class')).int();
    return ee.Feature(null, {
      epoch: EPOCH, epoch_id: EPOCH_ID, title: TITLE, class: cls,
      class_name: ee.List(CLASS_NAMES).get(cls.subtract(1)),
      mapped_area_km2: d.get('sum')
    });
  }));
  if (PRINT_AREAS) { print('Mapped area (km2):', areaFC); }

  // ==========================================================================
  // 7. EXPORTS (Tasks tab: click Run on each)
  // ==========================================================================
  Export.image.toDrive({
    image: lulc, description: '02_lulc_' + TAG, folder: DRIVE_FOLDER,
    fileNamePrefix: '02_lulc_' + TAG, region: geom, crs: CRS, scale: SCALE, maxPixels: 1e13
  });
  Export.table.toDrive({
    collection: samples, description: '02_training_samples_' + TAG, folder: DRIVE_FOLDER,
    fileNamePrefix: '02_training_samples_' + TAG, fileFormat: 'GeoJSON'
  });
  Export.table.toDrive({
    collection: areaFC, description: '02_mapped_area_' + TAG, folder: DRIVE_FOLDER,
    fileNamePrefix: '02_mapped_area_' + TAG, fileFormat: 'CSV',
    selectors: ['epoch', 'epoch_id', 'title', 'class', 'class_name', 'mapped_area_km2']
  });
  Export.table.toAsset({   // backup of your drawn points as a GEE asset
    collection: trainingPts, description: '02_training_points_asset_' + TAG,
    assetId: 'projects/ee-shahidusmaninfo/assets/training_points_' + TAG
  });
}

// Composite export runs even in labelling mode
Export.image.toDrive({
  image: ee.Image.cat([composite, nObs.toFloat(), satCount.toFloat()]),
  description: '02_composite_' + TAG, folder: DRIVE_FOLDER,
  fileNamePrefix: '02_composite_' + TAG, region: geom, crs: CRS, scale: SCALE, maxPixels: 1e13
});

// AOI outline on top
Map.addLayer(ee.Image().byte().paint(aoi, 1, 2), {palette: ['000000']}, 'Riyadh_city boundary', true);

// ============================================================================
// 8. LEGEND
// ============================================================================
var legend = ui.Panel({style: {position: 'bottom-left', padding: '8px 12px'}});
legend.add(ui.Label(EPOCH_ID + ' | ' + EPOCH + ': ' + TITLE,
  {fontWeight: 'bold', fontSize: '14px', margin: '0 0 6px 0'}));
legend.add(ui.Label('Landsat 8 OLI + Landsat 9 OLI-2 | ' + nListed + ' scenes, June-August median',
  {fontSize: '11px', color: '555555', margin: '0 0 6px 0'}));
CLASS_NAMES.forEach(function (n, i) {
  legend.add(ui.Panel([
    ui.Label('', {backgroundColor: '#' + CLASS_COLORS[i], padding: '8px', margin: '0 6px 4px 0'}),
    ui.Label(CLASS_VALUES[i] + '  ' + n, {margin: '0 0 4px 0'})
  ], ui.Panel.Layout.Flow('horizontal')));
});
Map.add(legend);
