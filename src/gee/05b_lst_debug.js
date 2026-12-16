/**
 * 05b_lst_debug.js | Riyadh SUHI | one-scene check of every step in 05_lst_landsat.js
 * Run it, then copy the whole Console output back. It finds which step masks all pixels.
 */
var aoi = ee.FeatureCollection('projects/ee-shahidusmaninfo/assets/Riyadh_city');
var g = aoi.geometry();
var ID = 'LC08_166043_20140715';

var l2 = ee.Image('LANDSAT/LC08/C02/T1_L2/' + ID);
var toa = ee.Image('LANDSAT/LC08/C02/T1_TOA/' + ID);
var ged = ee.Image('NASA/ASTER_GED/AG100_003');

function stats(name, img) {
  print(name, img.reduceRegion({
    reducer: ee.Reducer.minMax().combine(ee.Reducer.count(), null, true),
    geometry: g, scale: 300, maxPixels: 1e10
  }));
}

print('L2 bands', l2.bandNames(), 'TOA bands', toa.bandNames());
print('L2 projection', l2.select('SR_B4').projection(), 'TOA projection', toa.select('B10').projection());

var qaOk = l2.select('QA_PIXEL').bitwiseAnd(31).eq(0);
stats('1 QA clear (1 = clear)', qaOk);

var Tsen = toa.select('B10');
stats('2 Tsen (K)', Tsen);

var Lsen = ee.Image(774.8853).divide(ee.Image(1321.0789).divide(Tsen).exp().subtract(1)).rename('L');
stats('3 Lsen', Lsen);

var red = l2.select('SR_B4').multiply(0.0000275).add(-0.2);
var nir = l2.select('SR_B5').multiply(0.0000275).add(-0.2);
var ndvi = nir.subtract(red).divide(nir.add(red)).rename('ndvi');
stats('4 NDVI', ndvi);

var epsSoil = ged.select('emissivity_band13').add(ged.select('emissivity_band14'))
  .multiply(0.0005).unmask(0.966).rename('eps_soil');
stats('5 ASTER soil emissivity', epsSoil);

var fvc = ndvi.subtract(0.2).divide(0.3).clamp(0, 1).pow(2);
var eps = epsSoil.multiply(ee.Image(1).subtract(fvc)).add(fvc.multiply(0.973)).rename('eps');
stats('6 mixed emissivity', eps);

var w = 0.74;
var psi1 = 0.04019 * w * w + 0.02916 * w + 1.01523;
var psi2 = -0.38333 * w * w - 1.50294 * w + 0.20324;
var psi3 = 0.00918 * w * w + 1.36072 * w - 0.27514;
var gamma = Tsen.pow(2).divide(Lsen.multiply(1324)).rename('gamma');
stats('7a gamma', gamma);
var delta = Tsen.subtract(Tsen.pow(2).divide(1324)).rename('delta');
stats('7b delta', delta);
var inner = Lsen.multiply(psi1).add(psi2).divide(eps).add(psi3).rename('inner');
stats('7c inner term', inner);
var lstOld = gamma.multiply(inner).add(delta).subtract(273.15).rename('LST');
stats('7d LST old way', lstOld);

// FIX candidate: put every input on the Landsat 30 m grid in ONE image, then one expression
var proj = Tsen.projection();
var epsL = eps.resample('bilinear').reproject({crs: proj});
var stack = Tsen.rename('T').addBands(epsL.rename('e'));
var lst = stack.expression(
  '(T*T / (bg * (k1 / (exp(k2 / T) - 1)))) * ((p1 * (k1 / (exp(k2 / T) - 1)) + p2) / e + p3)' +
  ' + (T - T*T / bg) - 273.15',
  {T: stack.select('T'), e: stack.select('e'), k1: 774.8853, k2: 1321.0789, bg: 1324,
   p1: psi1, p2: psi2, p3: psi3}).rename('LST');
stats('7e LST FIXED (C)', lst);

var st = l2.select('ST_B10').multiply(0.00341802).add(149).subtract(273.15).rename('ST');
stats('8 C2 ST (C)', st);

var ok = lst.gt(0).and(lst.lt(85)).and(st.gt(0)).and(st.lt(85)).and(qaOk).rename('ok');
stats('9 all masks combined (1 = kept)', ok);
stats('10 LST minus ST (C)', lst.subtract(st).updateMask(ok).rename('diff'));

Map.centerObject(aoi, 9);
Map.addLayer(lst, {min: 35, max: 65, palette: ['2c7bb6', 'ffffbf', 'd7191c']}, 'LST JM&S');
Map.addLayer(st, {min: 35, max: 65, palette: ['2c7bb6', 'ffffbf', 'd7191c']}, 'C2 ST');
