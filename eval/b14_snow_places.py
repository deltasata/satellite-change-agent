"""B14 final part: new places where snow lies in winter (protocol: docs/METHODS.md section 15).

Written 3 December 2026, before any of these places was measured. None is in B12 (eval/b12_hard_places.py,
type T4) or B13 (eval/b13_snow_places.py). Coordinates are the town centres (the 5 km square is centred on
them). Month: the month in which the lasting snow usually arrives, from general climate knowledge, not
checked against snow records; north of 63 deg N, October (later months have too little daylight for
Sentinel-2). Day: the 15th of that month in 2022 and in 2024, moved by the record check of B12 if a listed
flood is near. Expected answer: no flood.
"""

# (id, lat, lon, month, what)
PLACES = [
    # north of 63 deg N: October
    ("kirkenes", 69.727, 30.045, 10, "Kirkenes, Norway"),
    ("alta", 69.969, 23.272, 10, "Alta, Norway"),
    ("vorkuta", 67.497, 64.061, 10, "Vorkuta, Russia"),
    ("salekhard", 66.530, 66.600, 10, "Salekhard, Russia"),
    ("dawson_city", 64.060, -139.432, 10, "Dawson City, Canada"),
    ("kajaani", 64.227, 27.728, 10, "Kajaani, Finland"),
    ("ostersund", 63.179, 14.636, 10, "Östersund, Sweden"),
    # boreal and continental interiors
    ("surgut", 61.254, 73.396, 10, "Surgut, Russia"),
    ("magadan", 59.568, 150.808, 10, "Magadan, Russia"),
    ("krasnoyarsk", 56.010, 92.852, 11, "Krasnoyarsk, Russia"),
    ("kirov", 58.603, 49.668, 11, "Kirov, Russia"),
    ("perm", 58.010, 56.229, 11, "Perm, Russia"),
    ("yekaterinburg", 56.838, 60.597, 11, "Yekaterinburg, Russia"),
    ("ulan_ude", 51.834, 107.584, 11, "Ulan-Ude, Russia"),
    ("chita", 52.034, 113.499, 11, "Chita, Russia"),
    ("hailar", 49.212, 119.765, 11, "Hailar, China"),
    ("changchun", 43.817, 125.324, 12, "Changchun, China"),
    ("prince_george", 53.917, -122.749, 11, "Prince George, Canada"),
    ("calgary", 51.045, -114.057, 11, "Calgary, Canada"),
    ("thunder_bay", 48.381, -89.247, 11, "Thunder Bay, Canada"),
    ("timmins", 48.477, -81.330, 11, "Timmins, Canada"),
    ("chibougamau", 49.913, -74.371, 11, "Chibougamau, Canada"),
    ("marquette", 46.544, -87.395, 11, "Marquette, Michigan"),
    ("minneapolis", 44.978, -93.265, 12, "Minneapolis, Minnesota"),
    ("ottawa", 45.421, -75.697, 12, "Ottawa, Canada"),
    ("kutchan", 42.901, 140.759, 12, "Kutchan, Japan"),
    # mountain towns
    ("hakuba", 36.698, 137.862, 12, "Hakuba, Japan"),
    ("chamonix", 45.924, 6.869, 12, "Chamonix, France"),
    ("cortina", 46.540, 12.136, 12, "Cortina d'Ampezzo, Italy"),
    ("zakopane", 49.299, 19.949, 12, "Zakopane, Poland"),
    ("banff", 51.178, -115.571, 11, "Banff, Canada"),
    ("erzurum", 39.904, 41.268, 12, "Erzurum, Turkey"),
    ("bariloche", -41.133, -71.310, 7, "San Carlos de Bariloche, Argentina"),
]
YEARS = (2022, 2024)
