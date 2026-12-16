  // ==========================================================================
  // 7. VALIDATION: independent accuracy and error-adjusted areas (Olofsson et al. 2014; D-13, D-26, D-27)
  // ==========================================================================
  // Paste this whole block at the END of the epoch script (after the legend). It runs only when the
  // map exists (READY). Same code for every epoch; TAG, lulc, trainingPts, geom come from above.
  //
  // HOW TO LABEL (mode 'random', the one used in the paper)
  //   1. Freeze the map first. If training points change later, the random points move and the
  //      labels you drew no longer sit on them.
  //   2. Untick every LULC layer and the training layers, so the map does not bias you.
  //   3. Create four point layers in Geometry Imports (names are case sensitive):
  //        builtup_Valid (1)   vegetation_Valid (2)   barrenLand_Valid (3)   water_Valid (4)
  //   4. Click Run. Magenta dots = validation points still to label.
  //      Choose the layer for what you see, then click ON the dot (a click counts if within 45 m).
  //   5. Click Run again at any time: labelled dots turn white, the Console shows progress.
  //      Red dots = clicks that are not on any validation point (delete them).
  //   6. When "still to label" is 0, run the 4 export tasks for this section.
  //   1989: label from the 1989 composite layers only, never from the basemap (present day).
  //
  // Mode 'drawn' uses your _Valid points wherever you put them. That is NOT a random sample:
  // accuracy will be optimistic and the error-adjusted areas are not valid. Diagnostic only.
  // ==========================================================================
  if (READY) {
    var VALIDATION_MODE = 'random';                   // 'random' (paper) or 'drawn' (diagnostic only)
    var VAL_ALLOC = {1: 100, 2: 75, 3: 208, 4: 75};   // D-26: 458 points
    var VAL_EXCLUDE_M = 90;                           // no validation point within 90 m of a training point
    var SNAP_M = 45;                                  // a drawn label belongs to a dot within 45 m
    var Z95 = 1.96;

    var VAL_LAYERS = [
      {name: 'builtup_Valid',    value: 1, obj: (typeof builtup_Valid    !== 'undefined') ? builtup_Valid    : null},
      {name: 'vegetation_Valid', value: 2, obj: (typeof vegetation_Valid !== 'undefined') ? vegetation_Valid : null},
      {name: 'barrenLand_Valid', value: 3, obj: (typeof barrenLand_Valid !== 'undefined') ? barrenLand_Valid : null},
      {name: 'water_Valid',      value: 4, obj: (typeof water_Valid      !== 'undefined') ? water_Valid      : null}
    ];
    var drawnVal = ee.FeatureCollection(VAL_LAYERS.filter(function (c) { return c.obj !== null; })
      .map(function (c) {
        return toTraining(c.obj, c.value).map(function (f) {
          return ee.Feature(f.geometry(), {ref_class: c.value});
        });
      })).flatten();
    var withinSnap = ee.Filter.withinDistance({distance: SNAP_M, leftField: '.geo', rightField: '.geo', maxError: 1});

    function addLonLat(f) {
      var ll = f.geometry().transform('EPSG:4326', 1).coordinates();
      return f.set({lon: ll.get(0), lat: ll.get(1)});
    }

    // ---------- reference sample ----------
    var labelled;
    if (VALIDATION_MODE === 'random') {
      var valDraw = lulc.rename('map_class').stratifiedSample({
        numPoints: 0, classBand: 'map_class', region: geom, scale: SCALE, projection: CRS, seed: SEED,
        classValues: CLASS_VALUES,
        classPoints: CLASS_VALUES.map(function (c) { return Math.ceil(VAL_ALLOC[c] * 1.6); }),
        geometries: true, dropNulls: true, tileScale: 4
      });
      valDraw = ee.Join.inverted().apply(valDraw, trainingPts, ee.Filter.withinDistance({
        distance: VAL_EXCLUDE_M, leftField: '.geo', rightField: '.geo', maxError: 1}));
      var valPicked = ee.FeatureCollection(CLASS_VALUES.map(function (c) {
        return valDraw.filter(ee.Filter.eq('map_class', c)).randomColumn('r_pick', SEED).sort('r_pick')
          .limit(VAL_ALLOC[c]);
      })).flatten();
      var valShuffled = valPicked.randomColumn('r_id', SEED + 1).sort('r_id');   // IDs carry no class information
      var valList = valShuffled.toList(valShuffled.size());
      var valPts = ee.FeatureCollection(ee.List.sequence(0, valList.size().subtract(1)).map(function (i) {
        var f = ee.Feature(valList.get(i));
        return ee.Feature(f.geometry(), {
          point_id: ee.String(TAG + '_V').cat(ee.Number(i).add(1).format('%03d')),
          map_class: f.get('map_class')
        });
      }));

      var joined = ee.Join.saveBest({matchKey: 'label', measureKey: 'dist_m'}).apply(valPts, drawnVal, withinSnap);
      labelled = joined.map(function (f) {
        var m = ee.Feature(f.get('label'));
        return addLonLat(ee.Feature(f.geometry(), {
          point_id: f.get('point_id'), map_class: f.get('map_class'),
          ref_class: m.get('ref_class'), dist_m: m.get('dist_m')
        }));
      });
      var toLabel = ee.Join.inverted().apply(valPts, drawnVal, withinSnap);
      var stray = ee.Join.inverted().apply(drawnVal, valPts, withinSnap);

      print('VALIDATION ' + TAG + ': points in sample', valPts.size(),
            'labelled', labelled.size(), 'still to label', toLabel.size(),
            'stray clicks (not on a point)', stray.size());
      Map.addLayer(labelled.style({color: 'ffffff', pointSize: 3}), {}, TAG + ' Validation: labelled', true);
      Map.addLayer(toLabel.style({color: 'ff00ff', pointSize: 5}), {}, TAG + ' Validation: TO LABEL', true);
      Map.addLayer(stray.style({color: 'ff0000', pointSize: 6}), {}, TAG + ' Validation: stray clicks', true);
    } else {
      labelled = lulc.rename('map_class').sampleRegions({
        collection: drawnVal, properties: ['ref_class'], scale: SCALE,
        projection: ee.Projection(CRS).atScale(SCALE), tileScale: 4, geometries: true
      }).map(function (f) { return addLonLat(f.set({point_id: '-', dist_m: 0})); });
      print('VALIDATION ' + TAG + ' (DRAWN MODE, DIAGNOSTIC ONLY): labelled points', labelled.size());
    }

    // ---------- strata weights from the map (pixel counts) ----------
    var valHist = ee.Dictionary(lulc.reduceRegion({
      reducer: ee.Reducer.frequencyHistogram(), geometry: geom, scale: SCALE, crs: CRS,
      maxPixels: 1e13, tileScale: 4
    }).get('lulc'));
    var pxList = CLASS_VALUES.map(function (c) { return ee.Number(valHist.get(String(c), 0)); });
    var totalPx = ee.Number(pxList.reduce(function (a, b) { return ee.Number(a).add(b); }, 0));
    var Atot = totalPx.multiply(SCALE * SCALE).divide(1e6);                       // km2
    var Wv = ee.Array(pxList.map(function (p) { return ee.Number(p).divide(totalPx); })).reshape([4, 1]);

    // ---------- Olofsson et al. (2014) estimators ----------
    var cm = labelled.errorMatrix('ref_class', 'map_class', CLASS_VALUES);       // rows reference, cols map
    var N = cm.array().transpose();                                                // n_ij: i = map, j = reference
    var ni = N.reduce(ee.Reducer.sum(), [1]);                                      // 4x1 points per map class
    var niSafe = ni.max(1);
    var niRep = niSafe.repeat(1, 4);
    var WRep = Wv.repeat(1, 4);
    var Q = N.divide(niRep);                                                       // n_ij / n_i
    var P = Q.multiply(WRep);                                                      // p_ij = W_i n_ij / n_i
    var I4 = ee.Array.identity(4);
    var pj = P.reduce(ee.Reducer.sum(), [0]);                                      // 1x4 estimated proportion of class j
    var pii = P.multiply(I4).reduce(ee.Reducer.sum(), [1]);                        // 4x1
    var UA = N.multiply(I4).reduce(ee.Reducer.sum(), [1]).divide(niSafe);          // 4x1 user's accuracy
    var PA = pii.divide(pj.transpose());                                           // 4x1 producer's accuracy
    var OA = ee.Number(pii.reduce(ee.Reducer.sum(), [0]).get([0, 0]));
    var dfRep = ni.subtract(1).max(1).repeat(1, 4);
    var seP = WRep.pow(2).multiply(Q).multiply(Q.multiply(-1).add(1)).divide(dfRep)
      .reduce(ee.Reducer.sum(), [0]).sqrt();                                       // 1x4 SE of p_j
    var seOA = ee.Number(Wv.pow(2).multiply(UA).multiply(UA.multiply(-1).add(1))
      .divide(ni.subtract(1).max(1)).reduce(ee.Reducer.sum(), [0]).get([0, 0])).sqrt();
    var adjKm2 = pj.multiply(Atot);
    var ciKm2 = seP.multiply(Atot).multiply(Z95);

    var accRows = ee.FeatureCollection(ee.List.sequence(0, 3).map(function (k) {
      k = ee.Number(k).int();
      return ee.Feature(null, {
        epoch: EPOCH, epoch_id: EPOCH_ID, title: TITLE, mode: VALIDATION_MODE,
        class: k.add(1), class_name: ee.List(CLASS_NAMES).get(k),
        n_sample: ni.get([k, 0]), mapped_km2: ee.Number(Wv.get([k, 0])).multiply(Atot),
        weight_Wi: Wv.get([k, 0]), users_acc: UA.get([k, 0]), producers_acc: PA.get([k, 0]),
        adjusted_km2: adjKm2.get([0, k]), ci95_km2: ciKm2.get([0, k])
      });
    }));
    var builtUA = ee.Number(UA.get([0, 0]));
    var gatePass = OA.gte(0.85).and(builtUA.gte(0.80));
    var oaRow = ee.Feature(null, {
      epoch: EPOCH, epoch_id: EPOCH_ID, title: TITLE, mode: VALIDATION_MODE, class: 0,
      class_name: 'Overall', n_sample: ni.reduce(ee.Reducer.sum(), [0]).get([0, 0]),
      mapped_km2: Atot, overall_acc: OA, overall_acc_ci95: seOA.multiply(Z95),
      gate_pass: ee.Algorithms.If(gatePass, 'PASS', 'FAIL')
    });
    var accFC = accRows.merge(ee.FeatureCollection([oaRow]));

    var cmRows = ee.FeatureCollection(ee.List.sequence(0, 3).map(function (k) {
      k = ee.Number(k).int();
      return ee.Feature(null, {
        epoch: EPOCH, map_class: k.add(1), map_name: ee.List(CLASS_NAMES).get(k),
        ref_1_builtup: N.get([k, 0]), ref_2_vegetation: N.get([k, 1]),
        ref_3_barren: N.get([k, 2]), ref_4_water: N.get([k, 3]), row_total: ni.get([k, 0])
      });
    }));

    print('VALIDATION ' + TAG + ' confusion matrix (rows = reference 1-4, cols = map 1-4)', cm);
    print('VALIDATION ' + TAG + ' overall accuracy (area-weighted, Olofsson)', OA, '+/- 95% CI', seOA.multiply(Z95));
    print('VALIDATION ' + TAG + ' gate (OA >= 0.85 and built-up UA >= 0.80)', ee.Algorithms.If(gatePass, 'PASS', 'FAIL'));
    print('VALIDATION ' + TAG + ' accuracy and error-adjusted areas', accFC);

    // ---------- exports (Tasks tab) -> save in data/raw/reference/ and outputs/tables/ ----------
    var vTag = (VALIDATION_MODE === 'random') ? '' : '_DRAWN_DIAGNOSTIC';
    Export.table.toDrive({
      collection: labelled, description: '02_validation_points_' + TAG + vTag, folder: DRIVE_FOLDER,
      fileNamePrefix: '02_validation_points_' + TAG + vTag, fileFormat: 'CSV',
      selectors: ['point_id', 'map_class', 'ref_class', 'dist_m', 'lon', 'lat']
    });
    Export.table.toDrive({
      collection: accFC, description: '02_accuracy_' + TAG + vTag, folder: DRIVE_FOLDER,
      fileNamePrefix: '02_accuracy_' + TAG + vTag, fileFormat: 'CSV',
      selectors: ['epoch', 'epoch_id', 'title', 'mode', 'class', 'class_name', 'n_sample', 'mapped_km2',
                  'weight_Wi', 'users_acc', 'producers_acc', 'adjusted_km2', 'ci95_km2',
                  'overall_acc', 'overall_acc_ci95', 'gate_pass']
    });
    Export.table.toDrive({
      collection: cmRows, description: '02_confusion_' + TAG + vTag, folder: DRIVE_FOLDER,
      fileNamePrefix: '02_confusion_' + TAG + vTag, fileFormat: 'CSV',
      selectors: ['epoch', 'map_class', 'map_name', 'ref_1_builtup', 'ref_2_vegetation',
                  'ref_3_barren', 'ref_4_water', 'row_total']
    });
    Export.table.toAsset({   // backup of your labels as a GEE asset
      collection: labelled, description: '02_validation_asset_' + TAG + vTag,
      assetId: 'projects/ee-shahidusmaninfo/assets/validation_points_' + TAG + vTag
    });
  }
