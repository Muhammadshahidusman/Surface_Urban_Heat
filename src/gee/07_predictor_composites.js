/**
 * 07_predictor_composites.js
 * Project : Riyadh Surface Urban Heat (E:\Projects\Surface_Urban_Heat)
 * Phase 5, task 5.1 (D-18, D-39)
 *
 * Predictor composites for all four epochs. Same scenes, mask (QA_PIXEL bits 0-4) and median as the
 * LULC composites (02_lulc_E*_*.js), with ONE change: an observation is dropped where any reflective
 * band is saturated (QA_RADSAT), so SWIR1-based predictors (NDBI, MNDWI, BSI, albedo) are valid
 * reflectance. v2 (D-39 amendment): a view is also dropped where any reflective band exceeds 1.0, because
 * QA_RADSAT misses part of the saturation. The LULC composites and maps are NOT changed (D-18 holds for land cover).
 * Pixels saturated in every clear view get no value (n_obs_unsat = 0) and are excluded in Phase 5.
 *
 * Output (Drive folder Riyadh_SUHI -> data/interim/predictors/):
 *   07_predcomp_<TAG>.tif  bands blue, green, red, nir, swir1, swir2, NDVI, NDBI, MNDWI, BSI,
 *                          n_obs_unsat (unsaturated, reflectance <= 1, clear views), n_obs_clear (all clear views)
 * Only E1_1989 and E2_2001 change in v2 (E3, E4 have no reflectance > 1); exporting all four keeps one version.
 * Run: paste into the Code Editor, Run, then start the four tasks in the Tasks tab.
 */

var aoi = ee.FeatureCollection('projects/ee-shahidusmaninfo/assets/Riyadh_city');
var geom = aoi.geometry();
var CRS = 'EPSG:32638';
var SCALE = 30;
var DRIVE_FOLDER = 'Riyadh_SUHI';
var EPOCH_IDS = {1989: 'E1', 2001: 'E2', 2013: 'E3', 2025: 'E4'};

// Scene lists copied verbatim from src/gee/02_lulc_E*_*.js (docs/10-epoch-scenes.md)
var SCENES = {
  1989: {
    L5: [   // 13 scenes
      'LT05_L2SP_165043_19890601_20200916_02_T1',
      'LT05_L2SP_166042_19890608_20200916_02_T1',
      'LT05_L2SP_166043_19890608_20200916_02_T1',
      'LT05_L2SP_166042_19890624_20200916_02_T1',
      'LT05_L2SP_166043_19890624_20200916_02_T1',
      'LT05_L2SP_165043_19890703_20200916_02_T1',
      'LT05_L2SP_166042_19890710_20200916_02_T1',
      'LT05_L2SP_166043_19890710_20200916_02_T1',
      'LT05_L2SP_165043_19890719_20200916_02_T1',
      'LT05_L2SP_166043_19890726_20200916_02_T1',
      'LT05_L2SP_165043_19890820_20201009_02_T1',
      'LT05_L2SP_166042_19890827_20200916_02_T1',
      'LT05_L2SP_166043_19890827_20200916_02_T1'
    ]
  },
  2001: {
    L5: [   // 13 scenes
      'LT05_L2SP_165043_20010602_20200906_02_T1',
      'LT05_L2SP_166042_20010609_20200906_02_T1',
      'LT05_L2SP_166043_20010609_20200906_02_T1',
      'LT05_L2SP_165043_20010618_20200906_02_T1',
      'LT05_L2SP_166042_20010625_20200906_02_T1',
      'LT05_L2SP_166043_20010625_20200906_02_T1',
      'LT05_L2SP_165043_20010704_20200906_02_T1',
      'LT05_L2SP_165043_20010720_20200906_02_T1',
      'LT05_L2SP_166042_20010727_20200906_02_T1',
      'LT05_L2SP_166043_20010727_20200906_02_T1',
      'LT05_L2SP_165043_20010805_20200906_02_T1',
      'LT05_L2SP_166043_20010812_20200905_02_T1',
      'LT05_L2SP_165043_20010821_20200905_02_T1'
    ],
    L7: [   // 6 scenes
      'LE07_L2SP_166042_20010601_20200917_02_T1',
      'LE07_L2SP_165043_20010610_20200917_02_T1',
      'LE07_L2SP_166042_20010617_20200917_02_T1',
      'LE07_L2SP_166043_20010617_20200917_02_T1',
      'LE07_L2SP_166043_20010703_20200917_02_T1',
      'LE07_L2SP_165043_20010728_20200917_02_T1'
    ]
  },
  2013: {
    L8: [   // 18 scenes
      'LC08_L2SP_165043_20130603_20200913_02_T1',
      'LC08_L2SP_166042_20130610_20200912_02_T1',
      'LC08_L2SP_166043_20130610_20200912_02_T1',
      'LC08_L2SP_165043_20130619_20200912_02_T1',
      'LC08_L2SP_166042_20130626_20200912_02_T1',
      'LC08_L2SP_166043_20130626_20200912_02_T1',
      'LC08_L2SP_165043_20130705_20200912_02_T1',
      'LC08_L2SP_166042_20130712_20200912_02_T1',
      'LC08_L2SP_166043_20130712_20200912_02_T1',
      'LC08_L2SP_165043_20130721_20200912_02_T1',
      'LC08_L2SP_166042_20130728_20200912_02_T1',
      'LC08_L2SP_166043_20130728_20200912_02_T1',
      'LC08_L2SP_165043_20130806_20200912_02_T1',
      'LC08_L2SP_166042_20130813_20200913_02_T1',
      'LC08_L2SP_166043_20130813_20200913_02_T1',
      'LC08_L2SP_165043_20130822_20200912_02_T1',
      'LC08_L2SP_166042_20130829_20200912_02_T1',
      'LC08_L2SP_166043_20130829_20200912_02_T1'
    ]
  },
  2025: {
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
  }
};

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
var RADSAT_MASK = {L5: 95, L7: 95, L8: 126, L9: 126};   // as in 02_lulc_E*_*.js
var MAX_SR = 1.0;   // attribution.max_valid_reflectance (D-39 amendment)

function prep(sensor) {
  return function (img) {
    var clear = img.select('QA_PIXEL').bitwiseAnd(31).eq(0);
    var unsat = img.select('QA_RADSAT').bitwiseAnd(RADSAT_MASK[sensor]).eq(0);
    var sr = img.select(BANDS_IN[sensor], BANDS_OUT).multiply(0.0000275).add(-0.2);
    // v2: QA_RADSAT misses part of the Landsat 5 SWIR1 saturation (values 1.0-1.2 and the 1.602 ceiling);
    // reflectance above MAX_SR in any band is physically impossible, so such views are dropped too
    var valid = sr.reduce(ee.Reducer.max()).lte(MAX_SR);
    return sr.updateMask(clear.and(unsat).and(valid))
      .addBands(clear.selfMask().rename('clear'));
  };
}

Object.keys(SCENES).forEach(function (epoch) {
  var tag = EPOCH_IDS[epoch] + '_' + epoch;
  var col = ee.ImageCollection([]);
  var n = 0;
  Object.keys(SCENES[epoch]).forEach(function (s) {
    n += SCENES[epoch][s].length;
    col = col.merge(ee.ImageCollection(COLLECTIONS[s])
      .filter(ee.Filter.inList('LANDSAT_PRODUCT_ID', SCENES[epoch][s])).map(prep(s)));
  });
  print(tag + ': scenes listed ' + n + ', found', col.size());
  var sr = col.select(BANDS_OUT).median();
  var img = ee.Image.cat([
    sr,
    sr.normalizedDifference(['nir', 'red']).rename('NDVI'),
    sr.normalizedDifference(['swir1', 'nir']).rename('NDBI'),
    sr.normalizedDifference(['green', 'swir1']).rename('MNDWI'),
    sr.expression('((S + R) - (N + B)) / ((S + R) + (N + B))', {
      S: sr.select('swir1'), R: sr.select('red'), N: sr.select('nir'), B: sr.select('blue')
    }).rename('BSI'),
    col.select('blue').count().rename('n_obs_unsat').toFloat(),
    col.select('clear').count().rename('n_obs_clear').toFloat()
  ]).clip(geom).toFloat();
  Map.addLayer(img.select('n_obs_unsat'), {min: 0, max: n, palette: ['cb181d', 'ffffbf', '1a9850']},
               tag + ' unsaturated clear views', false);
  Export.image.toDrive({
    image: img, description: '07_predcomp_' + tag, folder: DRIVE_FOLDER,
    fileNamePrefix: '07_predcomp_' + tag, region: geom, crs: CRS, scale: SCALE, maxPixels: 1e13
  });
});
Map.centerObject(aoi, 9);
