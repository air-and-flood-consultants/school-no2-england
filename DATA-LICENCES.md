# Data, licences and attribution

The code is Apache 2.0. The tables in `data/` are derived from the open data below and are published under the same terms as their
sources, which allow commercial use with attribution. None needs an account or a key. One source is used for testing and not republished:
see the note on council-run monitors.

| Data | Publisher | Licence | Used for |
|---|---|---|---|
| [NO2 measurements and modelled roadside values](https://compliance-data.defra.gov.uk/), 2023 and 2024, including the Urban NO2 Network of diffusion tubes | Defra | [Open Government Licence](https://uk-air.defra.gov.uk/data/gis-licences) v3.0 | fitting and testing |
| [Background NO2 map](https://uk-air.defra.gov.uk/data/pcm-data), 1 km, 2023 and 2024 | Defra | Open Government Licence v3.0 | the background |
| [Locally managed automatic monitoring](https://uk-air.defra.gov.uk/networks/network-info?view=nondefraaqmon), yearly averages | Defra UK-AIR, for many councils and airports | UK-AIR is published under the Open Government Licence v3.0 except where stated otherwise. See the note | testing only, not republished |
| [OS Open Roads](https://www.ordnancesurvey.co.uk/products/os-open-roads), October 2026 | Ordnance Survey | Open Government Licence v3.0 | distance to main roads |
| [Road traffic counts](https://roadtraffic.dft.gov.uk/downloads), average annual daily flow, 2023 and 2024, downloaded 23 December 2026 | Department for Transport | [Open Government Licence v3.0](https://roadtraffic.dft.gov.uk/about): "All content is available under the Open Government Licence v3.0, except where otherwise stated" | vehicles a day beside each school, as information, and a test that found no benefit |
| [Get Information about Schools](https://get-information-schools.service.gov.uk/), 22 December 2026 | Department for Education | Open Government Licence v3.0 | schools, pupils and free meals. No names of staff are kept |
| [Country outlines](https://geoportal.statistics.gov.uk/), December 2025 | Office for National Statistics | Open Government Licence v3.0 | keeping answers to England |
| [Sentinel-5P NO2](https://registry.opendata.aws/sentinel5p/), 2023 and 2024 | European Union, Copernicus | [Copernicus Sentinel data terms](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice) | a test that found no benefit |

**Council-run monitors.** UK-AIR says these readings belong to many custodians. We use them to test the model and to set the size of its
range, and publish only the summary. `scripts/build_data.py` writes them to `not_published/` on your own computer.

**Left out on purpose.** The London Air Quality Network's owners say its data is not for commercial use, and Air Quality England does not
state a licence. Neither is used, and the sites UK-AIR lists under the London network are removed too. Some airport sites
that remain once belonged to that network and are now run by the airport.

Attribution to keep if you reuse the tables:

> © Crown 2026 copyright Defra via uk-air.defra.gov.uk, licenced under the Open Government Licence (OGL). Contains Department for
> Education data and Department for Transport data licensed under the Open Government Licence v3.0. Source: Office for National Statistics licensed under the Open Government
> Licence v3.0. Contains OS data © Crown copyright and database right 2026. Contains
> modified Copernicus Sentinel data 2023 and 2024.

The demo page draws its background from OpenStreetMap tiles, © OpenStreetMap contributors. No OpenStreetMap data is in the tables or the
results.

## Where the build script looks for the downloads

```
os/oproad_essh_gb.zip        OS Open Roads, shapefile version, as downloaded (scripts/fetch_traffic.py gets the current release)
traffic/aadf.zip             written by scripts/fetch_traffic.py, which also gets the three air/lmam files
air/hub/                     written by scripts/fetch_monitors.py
air/s5p/no2_2023.npz, 2024   written by scripts/fetch_s5p.py
air/pcm_2023.csv, 2024       https://uk-air.defra.gov.uk/datastore/pcm/mapno22023.csv and mapno22024.csv
air/lmam_2023.rds, 2024      https://uk-air.defra.gov.uk/openair/LMAM/R_data/summary_annual_LMAM_2023.rds and 2024
air/lmam_meta.RData          https://uk-air.defra.gov.uk/openair/LMAM/R_data/LMAM_metadata.RData
ons/countries.geojson        fetched by scripts/build_data.py the first time it runs
air/gias.csv                 "All establishment data" from Get Information about Schools
```
