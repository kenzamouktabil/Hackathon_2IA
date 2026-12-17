# External data

| File in `external_dir` | Content | Exact URL | Version |
|---|---|---|---|
| `ne_10m_coastline.geojson` | World coastline, 1:10 million (Natural Earth, public domain) | https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_coastline.geojson | v5.1.2 |

Controlled by the constructor parameter `sensor_physics`. Used only to compute the distance from each station to the
sea. The raw file is read in `fit` (`pinn_physics.read_coast`). It contains no meteorological or wetness measurement.
