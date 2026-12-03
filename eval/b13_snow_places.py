"""B13 snow test: new places where snow lies in winter (protocol: docs/METHODS.md section 15).

Written 2 December 2026, before any of these places was measured. Coordinates are the town centres (the 5 km
square is centred on them). Month: the month in which the lasting snow usually arrives, from general climate
knowledge, not checked against snow records; north of 63 deg N, October, because later months have too
little daylight for Sentinel-2. Day: the 15th of that month in 2021 and in 2023, moved by the record check
of B12 if a listed flood is near. Expected answer: no flood.
"""

# (id, lat, lon, month, what)
PLACES = [
    # north of 63 deg N: October
    ("tromso", 69.649, 18.956, 10, "Tromsø, Norway"),
    ("lulea", 65.584, 22.154, 10, "Luleå, Sweden"),
    ("oulu", 65.012, 25.471, 10, "Oulu, Finland"),
    ("umea", 63.826, 20.263, 10, "Umeå, Sweden"),
    ("murmansk", 68.970, 33.075, 10, "Murmansk, Russia"),
    ("arkhangelsk", 64.540, 40.540, 10, "Arkhangelsk, Russia"),
    ("norilsk", 69.349, 88.201, 10, "Norilsk, Russia"),
    ("inuvik", 68.361, -133.723, 10, "Inuvik, Canada"),
    ("iqaluit", 63.749, -68.522, 10, "Iqaluit, Canada"),
    ("nome", 64.501, -165.406, 10, "Nome, Alaska"),
    # boreal and continental interiors
    ("yakutsk", 62.035, 129.732, 10, "Yakutsk, Russia"),
    ("whitehorse", 60.721, -135.057, 10, "Whitehorse, Canada"),
    ("petrozavodsk", 61.790, 34.360, 11, "Petrozavodsk, Russia"),
    ("syktyvkar", 61.668, 50.836, 11, "Syktyvkar, Russia"),
    ("tomsk", 56.490, 84.950, 11, "Tomsk, Russia"),
    ("novosibirsk", 55.030, 82.920, 11, "Novosibirsk, Russia"),
    ("irkutsk", 52.290, 104.280, 11, "Irkutsk, Russia"),
    ("astana", 51.170, 71.450, 11, "Astana, Kazakhstan"),
    ("harbin", 45.803, 126.535, 11, "Harbin, China"),
    ("thompson", 55.743, -97.855, 11, "Thompson, Canada"),
    ("edmonton", 53.546, -113.494, 11, "Edmonton, Canada"),
    ("saskatoon", 52.133, -106.670, 11, "Saskatoon, Canada"),
    ("winnipeg", 49.895, -97.138, 11, "Winnipeg, Canada"),
    ("fargo", 46.877, -96.790, 12, "Fargo, North Dakota"),
    ("duluth", 46.787, -92.100, 12, "Duluth, Minnesota"),
    ("sudbury", 46.490, -80.990, 12, "Sudbury, Canada"),
    ("asahikawa", 43.771, 142.365, 12, "Asahikawa, Japan"),
    ("aomori", 40.822, 140.747, 12, "Aomori, Japan"),
    # mountain towns
    ("zermatt", 46.020, 7.749, 11, "Zermatt, Switzerland"),
    ("st_moritz", 46.498, 9.839, 11, "St. Moritz, Switzerland"),
    ("leadville", 39.250, -106.292, 11, "Leadville, Colorado"),
    ("jackson_wy", 43.480, -110.762, 11, "Jackson, Wyoming"),
    ("ushuaia", -54.801, -68.303, 6, "Ushuaia, Argentina"),
]
YEARS = (2021, 2023)
