"""B12 part A2: places where water changes without a flood (docs/METHODS.md section 14).

Written 30 November 2026, 19:40 CET, before any of these places was measured. Coordinates are those of the
named water feature (the square of 5 km is centred on it). None of these places is in the present exam.

Types:
  T1  permanent water: sea harbours and coasts, large rivers through cities, lake shores, canal cities and moats
  T2  tidal flats: the sea covers and uncovers them twice a day
  T3  farm water: rice fields in the month farmers flood them
  T4  first snow: towns in the month the lasting snow usually arrives

Days: T1 and T2 on 15 April 2022 and 15 October 2023; T3 and T4 on the 15th of the given month in 2021 and
2023. A day with a listed flood nearby is moved one year later (docs/METHODS.md section 14).
"""

# (id, type, lat, lon, month for T3/T4 or None, what the water is)
PLACES = [
    # T1, sea harbours and coasts
    ("hamburg_port", "T1", 53.540, 9.930, None, "port of Hamburg on the Elbe"),
    ("rotterdam_botlek", "T1", 51.885, 4.300, None, "port of Rotterdam, Botlek basins"),
    ("marseille_port", "T1", 43.300, 5.360, None, "old port and coast of Marseille"),
    ("genoa_port", "T1", 44.405, 8.915, None, "port of Genoa"),
    ("valparaiso_bay", "T1", -33.035, -71.625, None, "bay and port of Valparaíso"),
    ("cape_town_harbour", "T1", -33.905, 18.430, None, "harbour of Cape Town"),
    ("singapore_keppel", "T1", 1.265, 103.830, None, "Keppel harbour, Singapore"),
    ("vancouver_burrard", "T1", 49.295, -123.105, None, "Burrard Inlet, Vancouver"),
    # T1, large rivers through cities
    ("cologne_rhine", "T1", 50.940, 6.965, None, "the Rhine at Cologne"),
    ("belgrade_confluence", "T1", 44.820, 20.450, None, "where the Sava meets the Danube, Belgrade"),
    ("cairo_nile", "T1", 30.045, 31.225, None, "the Nile at Cairo"),
    ("bangkok_chao_phraya", "T1", 13.725, 100.505, None, "the Chao Phraya at Bangkok"),
    ("st_louis_mississippi", "T1", 38.625, -90.185, None, "the Mississippi at St. Louis"),
    ("kinshasa_congo", "T1", -4.290, 15.290, None, "the Congo between Kinshasa and Brazzaville"),
    ("manaus_rio_negro", "T1", -3.135, -60.020, None, "the Rio Negro at Manaus"),
    ("lyon_rhone", "T1", 45.750, 4.835, None, "the Rhône and the Saône at Lyon"),
    # T1, lake shores
    ("geneva_lake", "T1", 46.215, 6.160, None, "Lake Geneva at Geneva"),
    ("chicago_lakefront", "T1", 41.880, -87.610, None, "Lake Michigan at Chicago"),
    ("entebbe_victoria", "T1", 0.055, 32.465, None, "Lake Victoria at Entebbe"),
    ("hangzhou_west_lake", "T1", 30.245, 120.145, None, "West Lake, Hangzhou"),
    # T1, canal cities and moats
    ("venice_lagoon", "T1", 45.437, 12.333, None, "Venice and its lagoon"),
    ("bruges_canals", "T1", 51.209, 3.225, None, "the canals of Bruges"),
    ("suzhou_moat", "T1", 31.305, 120.620, None, "the moat and canals of old Suzhou"),
    ("st_petersburg_neva", "T1", 59.935, 30.320, None, "the Neva and the canals of St Petersburg"),
    # T2, tidal flats
    ("wadden_neuwerk", "T2", 53.900, 8.500, None, "Wadden Sea flats near Neuwerk"),
    ("mont_saint_michel_bay", "T2", 48.640, -1.530, None, "the bay of Mont-Saint-Michel"),
    ("morecambe_bay", "T2", 54.120, -2.900, None, "Morecambe Bay"),
    ("cobequid_bay", "T2", 45.330, -63.700, None, "Cobequid Bay, Bay of Fundy"),
    ("rudong_flats", "T2", 32.550, 121.150, None, "tidal flats of Rudong, Jiangsu"),
    ("arcachon_basin", "T2", 44.680, -1.150, None, "the Arcachon basin"),
    # T3, rice fields flooded by farmers (month of flooding)
    ("vercelli_rice", "T3", 45.330, 8.420, 5, "rice fields of Vercelli, flooded in spring"),
    ("ebro_delta_rice", "T3", 40.700, 0.750, 5, "rice fields of the Ebro delta"),
    ("camargue_rice", "T3", 43.600, 4.500, 5, "rice fields of the Camargue"),
    ("albufera_rice", "T3", 39.300, -0.350, 5, "rice fields around the Albufera of Valencia"),
    ("colusa_rice_spring", "T3", 39.200, -122.000, 5, "rice fields of the Sacramento Valley, spring flooding"),
    ("butte_rice_winter", "T3", 39.450, -121.900, 12, "rice fields of the Sacramento Valley, flooded in winter for birds"),
    ("stuttgart_ar_rice", "T3", 34.500, -91.550, 5, "rice fields of the Grand Prairie, Arkansas"),
    ("niigata_rice", "T3", 37.850, 139.050, 5, "rice fields of the Niigata plain"),
    # T4, first lasting snow (month)
    ("kiruna", "T4", 67.855, 20.225, 10, "Kiruna, Sweden"),
    ("rovaniemi", "T4", 66.500, 25.730, 10, "Rovaniemi, Finland"),
    ("fairbanks", "T4", 64.840, -147.720, 10, "Fairbanks, Alaska"),
    ("yellowknife", "T4", 62.455, -114.375, 10, "Yellowknife, Canada"),
    ("davos", "T4", 46.800, 9.835, 11, "Davos, Switzerland"),
    ("anchorage", "T4", 61.200, -149.900, 11, "Anchorage, Alaska"),
    ("sapporo", "T4", 43.065, 141.350, 12, "Sapporo, Japan"),
    ("quebec_city", "T4", 46.815, -71.210, 12, "Quebec City, Canada"),
]

FIXED_DAYS = {"T1": ("2022-04-15", "2023-10-15"), "T2": ("2022-04-15", "2023-10-15")}
SNOW_FARM_YEARS = (2021, 2023)
